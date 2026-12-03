"""Task clln-e4-fss-prl: two rows of the finite-size paper note's section 8.2 (items 4 and 5), on the fss and off-diagonal drivers' machinery.

Part 1, the cascade's second-mode threshold, static (Part R section 5, eq. 5.1: a second orthogonal planted mode orders when g_2 S_h S_v = 1,
S_h and S_v the slope factors of the two layers in the state ordered along mode 1): planted two-mode matrices W_0 + lam_1 xi_1 eta_1^T +
lam_2 xi_2 eta_2^T (the fss driver's bulk and normalization, the patterns exactly orthogonal), the first mode held at a renormalised round-trip
gain g_1 of 1.2, 1.5 or 2.0, the second mode's gain g_2 scanned on a 0.02 grid across its predicted onset; 128 block-Gibbs chains started along
mode 1 (the fss static scan's Bachtis protocol: 300 sweeps, 75 burnt); the second mode's connected chiabs and Binder ratio along eta_2 / xi_2,
the first mode's frozen fraction and the per-node slope factors at every point; both machines (the probit two-temperature machine at beta 0.1
and the ordinary logistic RBM at the Bachtis init); three realizations. One JSON per row under results/e4_fss_prl/part1/.

Part 2, the swap test at N 1000 at ten realizations: the off-diagonal driver's first-transition rows (its schedules, rates, data and estimator)
at (500, 2000) and (2000, 500) on both machines, seeds 4 to 9 added to the landed seeds 0 to 3 (results/e4_rkm_offdiag/runs/), read with the
Bachtis estimator; the visible and hidden peaks, the swap ratio with its standard error, the layer split. The rows land under
results/e4_fss_prl/runs/ (the Bachtis Run's metrics.csv, config.json, log.txt) with one summary JSON per row under part2/.

Gain convention. A mode's bare two-sweep gain w^2 is the fss driver's w_eff^2 along the singular vector of the realized W most aligned with the
mode's planted pattern (the top singular vector for mode 1 when it is the stronger); its RENORMALISED gain g = w^2 / sqrt((1 + D_h^2)(1 + D_v^2))
on the probit machines and g = w^2 r_h r_v on the logistic RBM (Part R eq. 1.3: g = K_h K_v, the quantity of the fixed-point equations, whose
paramagnetic onset is g = 1 up to the bulk's coherent-loop shift of +0.01 to +0.02 at these shapes, Part AA).

Commands (results under results/e4_fss_prl/):
  theory | declare | amend | coord | bench | plan | static --rows FILE (a lane over Part 1's rows) | run2 --shape --arm --seed (a Part 2 row) |
  analyze | figures | status
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_fss_theory as FT  # noqa: E402

EXP = "e4_fss_prl"
ROOT = results_dir(EXP)
OFFDIAG_ROOT = results_dir("e4_rkm_offdiag")
THEORY_ROOT = results_dir("e4_rkm_theory")
COORD = Path("coord/clln_edges_fss_prl_agent.json")
BETA = 0.1
utcnow, jdump, jload = FT.utcnow, FT.jdump, FT.jload

# Part 1: (machine, N_v, N_h, beta_h, beta_v); the RBM's betas are read as "the logistic machine" by the fss driver's functions
P1_SHAPES = [("probit", 500, 2000, BETA, BETA), ("probit", 2000, 500, BETA, BETA), ("probit", 1000, 1000, BETA, BETA),
             ("rbm", 500, 2000, 1, 1), ("rbm", 2000, 500, 1, 1), ("rbm", 1000, 1000, 1, 1)]
G1_VALUES = [1.2, 1.5, 2.0]
P1_SEEDS = [0, 1, 2]
GRID_STEP = 0.02
GRID_HALF = 0.24            # the brief's dense window: the predicted onset - GRID_HALF to + GRID_HALF
DENSE_HALF = 0.20           # the dense window around the escape point found in the coarse pass
N_COARSE = 20               # points of the coarse pass from g_2 1.0 to the prediction + GRID_HALF
N_CHAINS, N_SWEEPS, BURN, M0 = 128, 300, 75, 0.68   # the fss static scan's Bachtis protocol, started along mode 1
# Part 2
P2_SHAPES = ("a", "b")                               # the off-diagonal driver's (500, 2000) and (2000, 500)
P2_ARMS = ("paper", "rbm_pcd")
P2_NEW_SEEDS = [4, 5, 6, 7, 8, 9]


def log(msg, name="log.txt"):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"
    with open(ROOT / name, "a") as f:
        f.write(line + "\n")
    print(line, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# the mean field of Part R at a planted mode-1 gain: fixed point, slope factors, second-mode threshold
# ---------------------------------------------------------------------------------------------------------------------
def renorm_factor(machine, n_v, n_h, beta_h, beta_v):
    """g = w^2 / factor: sqrt((1 + D_h^2)(1 + D_v^2)) for the probit machines, 1 / (r_h r_v) for the logistic RBM."""
    f = FT.layer_factors(machine, n_v, n_h, beta_h, beta_v)
    if machine == "rbm":
        return 1.0 / (f["r_h"] * f["r_v"]), f
    return math.sqrt((1 + f["D_h2"]) * (1 + f["D_v2"])), f


def layer_maps(machine, n_v, n_h, beta_h, beta_v, g):
    """The two layer maps F_h(m_v), F_v(m_h) of Part R eq. 1.2 at renormalised round-trip gain g (K_h = sqrt(g rho), K_v = sqrt(g / rho)) and
    the slope-factor functions S_h(m_v), S_v(m_h) (the mean slope at the operating point over the paramagnetic slope)."""
    f = FT.layer_factors(machine, n_v, n_h, beta_h, beta_v)
    rho = f["rho"]; Kh = math.sqrt(g * rho); Kv = math.sqrt(g / rho)
    if machine == "rbm":
        Dh, Dv = math.sqrt(f["D_h2"]), math.sqrt(f["D_v2"]); Kh0, Kv0 = Kh / f["r_h"], Kv / f["r_v"]
        Fh = lambda m: FT.gauss_mean(lambda u: np.tanh(Kh0 * m + u), Dh)
        Fv = lambda m: FT.gauss_mean(lambda u: np.tanh(Kv0 * m + u), Dv)
        Sh = lambda m: FT.gauss_mean(lambda u: 1 / np.cosh(Kh0 * m + u) ** 2, Dh) / f["r_h"]
        Sv = lambda m: FT.gauss_mean(lambda u: 1 / np.cosh(Kv0 * m + u) ** 2, Dv) / f["r_v"]
    else:
        from scipy.special import erf
        Fh = lambda m: float(erf(0.5 * math.sqrt(math.pi) * Kh * m))
        Fv = lambda m: float(erf(0.5 * math.sqrt(math.pi) * Kv * m))
        Sh = lambda m: math.exp(-(0.5 * math.sqrt(math.pi) * Kh * m) ** 2)
        Sv = lambda m: math.exp(-(0.5 * math.sqrt(math.pi) * Kv * m) ** 2)
    return dict(Fh=Fh, Fv=Fv, Sh=Sh, Sv=Sv, K_h=Kh, K_v=Kv, rho=rho, factors=f)


def mf_prediction(machine, n_v, n_h, beta_h, beta_v, g1):
    """The ordered fixed point along mode 1 at g_1, the slope factors there and the second mode's threshold 1 / (S_h S_v) (Part R eq. 5.1),
    with the mode form of the frozen fraction."""
    L = layer_maps(machine, n_v, n_h, beta_h, beta_v, g1)
    m_v = 0.9
    for _ in range(500):
        m_h = L["Fh"](m_v); m_new = L["Fv"](m_h)
        if abs(m_new - m_v) < 1e-13:
            m_v = m_new; break
        m_v = m_new
    m_h = L["Fh"](m_v)
    Sh, Sv = L["Sh"](m_v), L["Sv"](m_h)
    return dict(machine=machine, n_v=n_v, n_h=n_h, beta_h=beta_h, beta_v=beta_v, g1=g1, m_v1=m_v, m_h1=m_h, S_h=Sh, S_v=Sv, ShSv=Sh * Sv,
                g2_onset_mf=1.0 / (Sh * Sv), g2_over_g1=1.0 / (Sh * Sv * g1), frozen_fraction_mode=(n_v * m_v ** 2 + n_h * m_h ** 2) / (n_v + n_h),
                K_h=L["K_h"], K_v=L["K_v"], rho=L["rho"], renorm_factor=renorm_factor(machine, n_v, n_h, beta_h, beta_v)[0])


def part_r_threshold(machine, n_v, n_h, g1):
    """Part R's own number for the same cell (results/e4_rkm_theory/predictions.json rows: machine 'circuit' or 'probit' for the probit
    at beta 0.1, 'rbm' for the logistic machine), or None."""
    p = THEORY_ROOT / "predictions.json"
    if not p.exists():
        return None
    for r in jload(p)["rows"]:
        if r["n_v"] == n_v and r["n_h"] == n_h and abs(r["g_target"] - g1) < 1e-9 and abs(r["beta_h"] - BETA) < 1e-9 and abs(r["beta_v"] - BETA) < 1e-9:
            want = ("rbm",) if machine == "rbm" else ("probit", "circuit")
            if r["machine"] in want and r.get("cascade_g2_threshold") is not None:
                return dict(cascade_g2_threshold=r["cascade_g2_threshold"], S_h=r["S_h"], S_v=r["S_v"], m_v=r["m_v"], m_h=r["m_h"], machine=r["machine"])
    return None


# ---------------------------------------------------------------------------------------------------------------------
# the two-mode planted matrix and its mode gains
# ---------------------------------------------------------------------------------------------------------------------
def balanced_signs(rng, n):
    h = np.ones(n); h[: n // 2] = -1.0
    return rng.permutation(h)


class TwoModeInstance:
    """W(lam_1, lam_2) = Z + lam_1 xi_1 eta_1^T / sqrt(N_v N_h) + lam_2 xi_2 eta_2^T / sqrt(N_v N_h), xi_2 = xi_1 h_v and eta_2 = eta_1 h_h with
    balanced sign vectors h (exact orthogonality of the two modes on both layers); the bulk Z and the patterns drawn once per (shape, seed)."""

    def __init__(self, machine, n_v, n_h, beta_h, beta_v, seed):
        self.machine, self.n_v, self.n_h, self.beta_h, self.beta_v, self.seed = machine, n_v, n_h, beta_h, beta_v, seed
        rng = np.random.default_rng(7654321 + 1000 * seed + n_v + 3 * n_h + (17 if machine == "rbm" else 0))
        self.sigma = FT.rbm_sigma(n_v, n_h) if machine == "rbm" else FT.SIGMA0
        self.Z = rng.standard_normal((n_v, n_h)) * self.sigma
        self.xi1 = rng.choice([-1.0, 1.0], n_v); self.eta1 = rng.choice([-1.0, 1.0], n_h)
        self.xi2 = self.xi1 * balanced_signs(rng, n_v); self.eta2 = self.eta1 * balanced_signs(rng, n_h)
        assert abs(self.xi1 @ self.xi2) < 0.5 and abs(self.eta1 @ self.eta2) < 0.5
        self.P1 = np.outer(self.xi1, self.eta1) / math.sqrt(n_v * n_h); self.P2 = np.outer(self.xi2, self.eta2) / math.sqrt(n_v * n_h)
        self.g_h, self.g_v = FT.gains(machine, n_v, n_h, beta_h, beta_v)
        self.factor, self.factors = renorm_factor(machine, n_v, n_h, beta_h, beta_v)

    def W(self, lam1, lam2):
        return self.Z + lam1 * self.P1 + lam2 * self.P2

    def mode_gains(self, lam1, lam2):
        """Per planted mode k: the top singular pair of W_k = W - lam_other P_other (the other planted mode removed exactly, the bulk kept, so
        the mode's singular vector is unambiguous even when the two planted singular values cross), the bare w_eff^2 along that left vector,
        the renormalised gain, the alignments and the singular value; plus the full W's top singular values and their alignments."""
        W = self.W(lam1, lam2)
        out = dict(W=W)
        for k, (xi, eta, Wk) in enumerate(((self.xi1, self.eta1, W - lam2 * self.P2), (self.xi2, self.eta2, W - lam1 * self.P1)), start=1):
            U, S, Vt = np.linalg.svd(Wk, full_matrices=False)
            u = U[:, 0] * np.sign(U[:, 0] @ xi); v = Vt[0] * np.sign(Vt[0] @ eta)
            w = FT.weff_along(self.machine, Wk, u, self.g_h, self.g_v)
            out[f"mode{k}"] = dict(sv=float(S[0]), sv_second=float(S[1]), align_u=float(abs(u @ xi) / math.sqrt(self.n_v)), align_v=float(abs(v @ eta) / math.sqrt(self.n_h)), w_bare=w, w2_bare=w * w, g=w * w / self.factor, u=u, v=v)
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        out["full_sv_top4"] = S[:4].tolist()
        out["full_align_u_top2_vs_xi"] = [[float(abs(U[:, i] @ xi) / math.sqrt(self.n_v)) for xi in (self.xi1, self.xi2)] for i in range(2)]
        return out

    def lam_for_gain(self, which, g_target, lam_other, guess=None, tol=1e-4, max_eval=40):
        """lam_k such that mode k's renormalised gain equals g_target (lam_other fixed on the other mode): a bracketed secant (Illinois) on the
        monotone gain, the bracket expanded from the guess (lam proportional to sqrt g to first order)."""
        def gain(lam):
            mg = self.mode_gains(lam, lam_other) if which == 1 else self.mode_gains(lam_other, lam)
            return mg[f"mode{which}"]["g"] - g_target
        if guess is None:
            guess = math.sqrt(g_target * self.factor / ((2 / math.pi) * self.g_h * self.g_v)) if self.machine != "rbm" else math.sqrt(g_target * self.factor)
        lo, hi = 0.85 * guess, 1.15 * guess; flo, fhi = gain(lo), gain(hi); n = 2
        while flo > 0:
            lo *= 0.7; flo = gain(lo); n += 1
        while fhi < 0:
            hi *= 1.3; fhi = gain(hi); n += 1
        side = 0
        while n < max_eval:
            mid = hi - fhi * (hi - lo) / (fhi - flo); fm = gain(mid); n += 1
            if abs(fm) < tol:
                return mid
            if fm < 0:
                lo, flo = mid, fm
                if side == -1:
                    fhi *= 0.5
                side = -1
            else:
                hi, fhi = mid, fm
                if side == 1:
                    flo *= 0.5
                side = 1
        return 0.5 * (lo + hi)


# ---------------------------------------------------------------------------------------------------------------------
# the sampler: block-Gibbs chains started along mode 1, moments along four directions per layer, per-node time means
# ---------------------------------------------------------------------------------------------------------------------
def sample_two_mode(inst, W, modes, n_chains, n_sweeps, burn, gen, m_well, m0=M0):
    """Block-Gibbs chains started along mode 1; moments along four directions per layer over ALL kept samples and over the IN-WELL samples
    (the sweeps whose visible magnetization along xi_1 exceeds half the mean-field mode-1 value m_well, both signs), the in-well fraction, the
    per-chain time means, and the per-node time means sign-folded by each sample's sign along xi_1 over the in-well samples."""
    import torch
    from clln_edges import rkm
    machine = inst.machine; n_v, n_h = inst.n_v, inst.n_h
    Wt = torch.tensor(W, dtype=torch.float32)
    dirs_v = np.stack([modes["mode1"]["u"], inst.xi1 / math.sqrt(n_v), modes["mode2"]["u"], inst.xi2 / math.sqrt(n_v)], 1)
    dirs_h = np.stack([modes["mode1"]["v"], inst.eta1 / math.sqrt(n_h), modes["mode2"]["v"], inst.eta2 / math.sqrt(n_h)], 1)
    Dv = torch.tensor(dirs_v, dtype=torch.float32); Dh = torch.tensor(dirs_h, dtype=torch.float32)
    p = 0.5 * (1 + m0)
    x = torch.tensor(inst.xi1, dtype=torch.float32)[None].repeat(n_chains, 1)
    x = torch.where(torch.rand((n_chains, n_v), generator=gen) > p, -x, x)
    thr = 0.5 * m_well                                  # the in-well threshold on the magnetization along xi1 (m = xi . s / N_v in [-1, 1])
    mv = []; mh = []; sum_x = torch.zeros(n_v, dtype=torch.float64); sum_y = torch.zeros(n_h, dtype=torch.float64); n_fold = 0
    for t in range(n_sweeps):
        ah = x @ Wt
        ph = torch.sigmoid(2 * ah) if machine == "rbm" else 0.5 * (1 + torch.erf(inst.g_h * ah / math.sqrt(2.0)))
        y = 2.0 * (torch.rand(ph.shape, generator=gen) < ph).float() - 1.0
        av = y @ Wt.T
        pv = torch.sigmoid(2 * av) if machine == "rbm" else 0.5 * (1 + torch.erf(inst.g_v * av / math.sqrt(2.0)))
        x = 2.0 * (torch.rand(pv.shape, generator=gen) < pv).float() - 1.0
        if t >= burn:
            pv_ = (x @ Dv) / math.sqrt(n_v); ph_ = (y @ Dh) / math.sqrt(n_h); mv.append(pv_); mh.append(ph_)
            m1 = pv_[:, 1]                                              # the magnetization along xi1
            w = (m1.abs() > thr).float() * torch.sign(m1)
            sum_x += (w[:, None] * x).double().sum(0); sum_y += (w[:, None] * y).double().sum(0); n_fold += int((w != 0).sum())
    Mv = torch.stack(mv).double().numpy(); Mh = torch.stack(mh).double().numpy()      # (T, B, 4), spin units m = u . s / sqrt(N)
    node_v = (sum_x / max(n_fold, 1)).numpy(); node_h = (sum_y / max(n_fold, 1)).numpy()
    well = np.abs(Mv[:, :, 1]) > thr                                                   # (T, B): the in-well samples by the visible layer's xi1 amplitude

    def moments(M, n, mask=None):
        F = M.reshape(-1, M.shape[-1]) if mask is None else M[mask]
        if F.shape[0] < 8:
            return dict(chi=[float("nan")] * 4, chiabs=[float("nan")] * 4, m_mean=[float("nan")] * 4, m_abs=[float("nan")] * 4, binder=[float("nan")] * 4, n_samples=int(F.shape[0]))
        m1 = F.mean(0); m2 = (F ** 2).mean(0); mabs = np.abs(F).mean(0); m4 = (F ** 4).mean(0)
        return dict(chi=(n * (m2 - m1 ** 2)).tolist(), chiabs=(n * (m2 - mabs ** 2)).tolist(), m_mean=m1.tolist(), m_abs=mabs.tolist(),
                    binder=(m4 / np.maximum(m2 ** 2, 1e-30)).tolist(), n_samples=int(F.shape[0]))

    def extra(M, n):
        cm = M.mean(0)
        return dict(chain_mean_abs=np.abs(cm).mean(0).tolist(), chain_mean_sd=cm.std(0).tolist(), tau=[float(rkm.integrated_autocorr(M[:, :, k])) for k in range(M.shape[-1])])
    out_v = dict(moments(Mv, n_v), **extra(Mv, n_v), well=moments(Mv, n_v, well)); out_h = dict(moments(Mh, n_h), **extra(Mh, n_h), well=moments(Mh, n_h, well))
    frac_chain = well.mean(0)                                                          # per chain, the fraction of its kept sweeps in the well
    return dict(v=out_v, h=out_h, node_v=node_v, node_h=node_h, in_well_fraction=float(well.mean()), chains_in_well_end=float(well[-1].mean()),
                chains_mostly_in_well=float((frac_chain > 0.5).mean()), n_fold=n_fold, directions=["mode1_singular", "xi1", "mode2_singular", "xi2"])


def slope_factors_from_nodes(inst, node_v, node_h):
    """The per-node slope factors of Part AF (the mean slope of each layer's map at the measured per-node means over the paramagnetic slope):
    probit S_i = exp(-(erfinv m_i)^2); logistic S_i = E_z sech^2(a_i + D z) / E_z sech^2(D z) with a_i inverted from m_i = E_z tanh(a_i + D z)."""
    mv = np.clip(node_v, -0.999999, 0.999999); mh = np.clip(node_h, -0.999999, 0.999999)
    if inst.machine != "rbm":
        from scipy.special import erfinv
        Sv = np.exp(-erfinv(mv) ** 2); Sh = np.exp(-erfinv(mh) ** 2)
    else:
        f = inst.factors; X, Wq = FT._GH_X, FT._GH_W / np.sum(FT._GH_W)
        def layer(m, D, r):
            a_lo = np.zeros_like(m); a_hi = np.full_like(m, 12.0); am = np.abs(m)
            for _ in range(50):
                a = 0.5 * (a_lo + a_hi)
                val = (np.tanh(a[:, None] + D * X[None, :]) * Wq[None, :]).sum(1)
                a_lo = np.where(val < am, a, a_lo); a_hi = np.where(val < am, a_hi, a)
            a = 0.5 * (a_lo + a_hi)
            return (Wq[None, :] / np.cosh(a[:, None] + D * X[None, :]) ** 2).sum(1) / r
        Sv = layer(mv, math.sqrt(f["D_v2"]), f["r_v"]); Sh = layer(mh, math.sqrt(f["D_h2"]), f["r_h"])
    return dict(S_v_node=float(Sv.mean()), S_h_node=float(Sh.mean()), frozen_fraction_exact=float((np.sum(node_v ** 2) + np.sum(node_h ** 2)) / (inst.n_v + inst.n_h)),
                m_v1_node=float(abs(node_v @ inst.xi1) / inst.n_v), m_h1_node=float(abs(node_h @ inst.eta1) / inst.n_h))


def linear_chain_onset(inst, W, m_v_start):
    """The matrix-exact per-node mean field on the realized W (the analogue of the width scouts' full reduced chain for a second mode): the
    deterministic fixed point along mode 1 with the bulk's Gaussian smoothing per node, then the eigenvalues of the linearised two-step map
    there; returns the eigenvalue of the mode-2 direction (the onset is where it crosses 1), the mode-1 direction's (stable below 1) and the
    per-node slope factors of that fixed point."""
    g_h, g_v = inst.g_h, inst.g_v; n_v, n_h = inst.n_v, inst.n_h
    if inst.machine == "rbm":
        g_h = g_v = 1.0
    W2 = W ** 2
    m_v = m_v_start.copy()
    xi2n = inst.xi2 / math.sqrt(n_v); eta2n = inst.eta2 / math.sqrt(n_h)
    for _ in range(400):
        m_v = m_v - (m_v @ xi2n) * xi2n                           # the mode-1 branch: mode 2's component projected out at every step
        Vh = g_h ** 2 * (W2.T @ (1 - m_v ** 2))                   # per-node field variance from the visible layer's fluctuations
        if inst.machine == "rbm":
            # E_z tanh(a + D z): quadrature per node
            a_h = (W.T @ m_v); Dh = np.sqrt(Vh)
            m_h = (np.tanh(a_h[:, None] + Dh[:, None] * FT._GH_X[None, :]) * FT._GH_W[None, :]).sum(1) / np.sum(FT._GH_W)
            m_h = m_h - (m_h @ eta2n) * eta2n
            Vv = (W2 @ (1 - m_h ** 2)); a_v = W @ m_h; Dv = np.sqrt(Vv)
            m_new = (np.tanh(a_v[:, None] + Dv[:, None] * FT._GH_X[None, :]) * FT._GH_W[None, :]).sum(1) / np.sum(FT._GH_W)
        else:
            from scipy.special import erf
            a_h = g_h * (W.T @ m_v) / np.sqrt(2 * (1 + Vh)); m_h = erf(a_h); m_h = m_h - (m_h @ eta2n) * eta2n
            Vv = g_v ** 2 * (W2 @ (1 - m_h ** 2)); a_v = g_v * (W @ m_h) / np.sqrt(2 * (1 + Vv)); m_new = erf(a_v)
        if np.max(np.abs(m_new - m_v)) < 1e-12:
            m_v = m_new; break
        m_v = m_new
    # the linearised maps: dm_h / dm_v = diag(s_h) J^T, dm_v / dm_h = diag(s_v) J' with the slope renormalisation 1 / sqrt(1 + V) per node
    if inst.machine == "rbm":
        s_h = (FT._GH_W[None, :] / np.cosh(a_h[:, None] + Dh[:, None] * FT._GH_X[None, :]) ** 2).sum(1) / np.sum(FT._GH_W)
        s_v = (FT._GH_W[None, :] / np.cosh(a_v[:, None] + Dv[:, None] * FT._GH_X[None, :]) ** 2).sum(1) / np.sum(FT._GH_W)
        Bh = W.T * s_h[:, None]; Bv = W * s_v[:, None]
    else:
        s_h = np.exp(-a_h ** 2) * math.sqrt(2 / math.pi) * g_h / np.sqrt(1 + Vh); s_v = np.exp(-a_v ** 2) * math.sqrt(2 / math.pi) * g_v / np.sqrt(1 + Vv)
        Bh = W.T * s_h[:, None]; Bv = W * s_v[:, None]
    # G = Bv Bh (N_v x N_v) is similar to the symmetric diag(sqrt s_v) W diag(s_h) W^T diag(sqrt s_v) ... use the SVD of M = D_v^{1/2} W D_h^{1/2} (scaled)
    if inst.machine == "rbm":
        M = np.sqrt(s_v)[:, None] * W * np.sqrt(s_h)[None, :]
    else:
        M = np.sqrt(s_v / s_v.max())[:, None] * W * np.sqrt(s_h / s_h.max())[None, :]
        M = M * math.sqrt(s_v.max() * s_h.max())
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    lam = S ** 2
    al2 = np.abs(U[:, :8].T @ (np.sqrt(np.abs(s_v)) * inst.xi2)); al1 = np.abs(U[:, :8].T @ (np.sqrt(np.abs(s_v)) * inst.xi1))
    i2 = int(np.argmax(al2)); i1 = int(np.argmax(al1))
    return dict(eig_mode2=float(lam[i2]), eig_mode1=float(lam[i1]), eig_top=float(lam[0]), index_mode2=i2, index_mode1=i1, m_v1_fixed=float(abs(m_v @ inst.xi1) / n_v), m_h1_fixed=float(abs(m_h @ inst.eta1) / n_h),
                S_v_fixed=float(np.mean(np.exp(-a_v ** 2))) if inst.machine != "rbm" else float(np.mean(s_v) / inst.factors["r_v"]),
                S_h_fixed=float(np.mean(np.exp(-a_h ** 2))) if inst.machine != "rbm" else float(np.mean(s_h) / inst.factors["r_h"]))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1 rows
# ---------------------------------------------------------------------------------------------------------------------
def row_id(machine, n_v, n_h, g1, seed, tag=""):
    return f"{machine}_{n_v}x{n_h}_g1_{g1:.1f}_s{seed}" + (f"_{tag}" if tag else "")


def coarse_grid(pred):
    """Pass 1: N_COARSE points evenly spaced from g_2 1.0 to the predicted onset + GRID_HALF (the whole region from no shift to the mean field)."""
    hi = pred + GRID_HALF
    if hi - 1.0 <= 0.5:
        return [round(1.0 + GRID_STEP * k, 4) for k in range(int(round((hi - 1.0) / GRID_STEP)) + 1)]
    return [round(1.0 + (hi - 1.0) * k / (N_COARSE - 1), 4) for k in range(N_COARSE)]


def escape_point(points):
    """The in-well fraction through 0.5 over the scanned points (interpolated), or None when the chains stay in the mode-1 well everywhere."""
    g = np.array([p["mode2"]["g"] for p in points]); f = np.array([p["in_well_fraction"] for p in points]); o = np.argsort(g); g, f = g[o], f[o]
    dn = np.where(f < 0.5)[0]
    if not dn.size:
        return None
    j = dn[0]
    return float(g[0]) if j == 0 else float(g[j - 1] + (f[j - 1] - 0.5) * (g[j] - g[j - 1]) / (f[j - 1] - f[j]))


def dense_grid(pred, esc):
    """Pass 2: the GRID_STEP grid over the escape point +- DENSE_HALF (clipped below at 1.0) when the chains escape inside the coarse pass, and the
    brief's window over the mean-field prediction +- GRID_HALF unless the escape sits more than 0.3 below that window (the clause is then decided
    by the coarse pass: every chain has left the mode-1 state before the window)."""
    pts = []
    if esc is not None:
        lo = max(1.0, esc - DENSE_HALF); pts += [round(lo + GRID_STEP * k, 4) for k in range(int(round(2 * DENSE_HALF / GRID_STEP)) + 1)]
    if esc is None or esc > pred - GRID_HALF - 0.3:
        pts += [round(pred - GRID_HALF + GRID_STEP * k, 4) for k in range(int(round(2 * GRID_HALF / GRID_STEP)) + 1)]
    return sorted(set(pts))


def run_part1_row(machine, n_v, n_h, beta_h, beta_v, g1, seed, n_sweeps=N_SWEEPS, burn=BURN, tag="", lin=True):
    import torch
    out_dir = ROOT / "part1"; out_dir.mkdir(parents=True, exist_ok=True)
    rid = row_id(machine, n_v, n_h, g1, seed, tag); path = out_dir / f"{rid}.json"
    t0 = time.time()
    pred = mf_prediction(machine, n_v, n_h, beta_h, beta_v, g1); partr = part_r_threshold(machine, n_v, n_h, g1)
    inst = TwoModeInstance(machine, n_v, n_h, beta_h, beta_v, seed)
    lam1 = inst.lam_for_gain(1, g1, 0.0)
    base = inst.mode_gains(lam1, 0.0)
    points = []

    def scan(grid, which):
        for g2 in grid:
            if any(abs(g2 - q["g2_target"]) < 0.005 for q in points):
                continue
            lam2 = inst.lam_for_gain(2, g2, lam1, guess=lam1 * math.sqrt(g2 / g1))
            modes = inst.mode_gains(lam1, lam2); W = modes["W"]
            gen = torch.Generator().manual_seed(4242 + seed * 101 + int(round(g2 * 1000)) + n_v)
            rec = sample_two_mode(inst, W, modes, N_CHAINS, n_sweeps, burn, gen, pred["m_v1"])
            sf = slope_factors_from_nodes(inst, rec.pop("node_v"), rec.pop("node_h"))
            pt = dict(g2_target=g2, lam2=lam2, pass_=which, mode1={k: v for k, v in modes["mode1"].items() if k not in ("u", "v")}, mode2={k: v for k, v in modes["mode2"].items() if k not in ("u", "v")},
                      full_sv_top4=modes["full_sv_top4"], full_align_u_top2_vs_xi=modes["full_align_u_top2_vs_xi"], **rec, **sf)
            if lin:
                pt["linear"] = linear_chain_onset(inst, W, M0 * inst.xi1)
            points.append(pt)
            print(f"{rid} {which} g2 {g2:.3f} (meas {modes['mode2']['g']:.4f}, g1 {modes['mode1']['g']:.4f}) well {rec['in_well_fraction']:.2f} chi2w h {rec['h']['well']['chi'][3]:.2f} v {rec['v']['well']['chi'][3]:.2f} chiabs2w h {rec['h']['well']['chiabs'][3]:.2f} "
                  f"|m2| h {rec['h']['m_abs'][3]:.3f} binder_w {rec['h']['well']['binder'][3]:.2f} |m1| {sf['m_v1_node']:.3f} {sf['m_h1_node']:.3f} S {sf['S_h_node']:.3f} {sf['S_v_node']:.3f}"
                  + (f" lin eig2 {pt['linear']['eig_mode2']:.3f}" if lin else "") + f" {time.time() - t0:.0f}s", flush=True)
    cg = coarse_grid(pred["g2_onset_mf"]); scan(cg, "coarse")
    esc = escape_point(points); dg = dense_grid(pred["g2_onset_mf"], esc); scan(dg, "dense")
    points.sort(key=lambda q: q["g2_target"])
    rec = dict(id=rid, machine=machine, n_v=n_v, n_h=n_h, beta_h=beta_h, beta_v=beta_v, g1=g1, seed=seed, tag=tag, lam1=lam1,
               base_modes={k: ({kk: vv for kk, vv in v.items() if kk not in ("u", "v")} if isinstance(v, dict) else v) for k, v in base.items() if k != "W"},
               protocol=dict(n_chains=N_CHAINS, n_sweeps=n_sweeps, burn=burn, start=f"along xi1 at m0 {M0}", in_well_threshold=0.5 * pred["m_v1"]), prediction_mf=pred, prediction_part_r=partr,
               grid=dict(coarse=cg, escape_after_coarse=esc, dense=dg), points=points, seconds=time.time() - t0, generated=utcnow())
    jdump(rec, path)
    return rec


def part1_rows_in_order():
    """Part 1's rows in the declared priority order: g_1 1.2 and 1.5 first (probit then RBM, shapes, seeds), g_1 2.0 last (the cut order's first item)."""
    rows = []
    for g1 in (1.2, 1.5):
        for seed in P1_SEEDS:
            for (m, nv, nh, bh, bv) in P1_SHAPES:
                rows.append((m, nv, nh, bh, bv, g1, seed))
    for seed in P1_SEEDS:
        for (m, nv, nh, bh, bv) in P1_SHAPES:
            rows.append((m, nv, nh, bh, bv, 2.0, seed))
    return rows


def cmd_static(a):
    """A lane over a rows file (lines `p1 MACHINE NV NH BH BV G1 SEED`), mkdir claims, one JSON per row; the lane skips finished rows."""
    claims = ROOT / "claims"; claims.mkdir(parents=True, exist_ok=True)
    for line in open(a.rows):
        parts = line.split()
        if not parts or parts[0] != "p1":
            continue
        m, nv, nh, bh, bv, g1, seed = parts[1], int(parts[2]), int(parts[3]), float(parts[4]), float(parts[5]), float(parts[6]), int(parts[7])
        tag = parts[8] if len(parts) > 8 else ""; sweeps = int(parts[9]) if len(parts) > 9 else a.sweeps; burn = sweeps // 4
        rid = row_id(m, nv, nh, g1, seed, tag)
        if (ROOT / "part1" / f"{rid}.json").exists():
            continue
        try:
            os.mkdir(claims / rid)
        except FileExistsError:
            continue
        log(f"lane core {a.core} start {rid}", "lane_events.txt")
        run_part1_row(m, nv, nh, bh, bv, g1, seed, n_sweeps=sweeps, burn=burn, tag=tag, lin=not a.no_lin)
        log(f"lane core {a.core} done {rid}", "lane_events.txt")


def cmd_bench(a):
    """One point per machine at (2000, 500): the cost of the bisection, the sampling and the linear reader (bench.json)."""
    import torch
    out = {}
    for (m, nv, nh, bh, bv) in [("probit", 2000, 500, BETA, BETA), ("rbm", 2000, 500, 1, 1), ("probit", 1000, 1000, BETA, BETA)]:
        pred = mf_prediction(m, nv, nh, bh, bv, 1.2); inst = TwoModeInstance(m, nv, nh, bh, bv, 0)
        t = time.time(); lam1 = inst.lam_for_gain(1, 1.2, 0.0); t_bis1 = time.time() - t
        g2 = 0.5 * (1 + pred["g2_onset_mf"]); guess = lam1 * math.sqrt(g2 / 1.2)
        t = time.time(); lam2 = inst.lam_for_gain(2, g2, lam1, guess=guess); t_bis2 = time.time() - t
        modes = inst.mode_gains(lam1, lam2); W = modes["W"]
        gen = torch.Generator().manual_seed(1)
        t = time.time(); rec = sample_two_mode(inst, W, modes, N_CHAINS, N_SWEEPS, BURN, gen, pred["m_v1"]); t_samp = time.time() - t
        t = time.time(); sf = slope_factors_from_nodes(inst, rec["node_v"], rec["node_h"]); t_sf = time.time() - t
        t = time.time(); lin = linear_chain_onset(inst, W, M0 * inst.xi1); t_lin = time.time() - t
        n_pts = len(coarse_grid(pred["g2_onset_mf"])) + 21
        row = dict(t_bisect_lam1_s=t_bis1, t_bisect_lam2_s=t_bis2, t_sample_s=t_samp, t_slope_factors_s=t_sf, t_linear_s=t_lin, n_points_g1_1p2=n_pts,
                   est_row_min=n_pts * (t_bis2 + t_samp + t_sf + t_lin) / 60, g2_meas=modes["mode2"]["g"], g1_meas=modes["mode1"]["g"], chiabs2_h=rec["h"]["chiabs"][3],
                   eig_mode2_linear=lin["eig_mode2"], m1_fixed=(lin["m_v1_fixed"], lin["m_h1_fixed"]), S_fixed=(lin["S_h_fixed"], lin["S_v_fixed"]), S_node=(sf["S_h_node"], sf["S_v_node"]), S_mf=(pred["S_h"], pred["S_v"]),
                   m1_node=(sf["m_v1_node"], sf["m_h1_node"]), in_well=rec["in_well_fraction"], chi2_well_h=rec["h"]["well"]["chi"][3], load=float(open("/proc/loadavg").read().split()[0]))
        out[f"{m}_{nv}x{nh}"] = row; print(m, nv, nh, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    jdump(out, ROOT / "bench.json")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the off-diagonal driver's rows under this root
# ---------------------------------------------------------------------------------------------------------------------
_P2 = {}


def install_part2():
    """Install the off-diagonal driver's machinery (its install moves the Bachtis and collapse roots to its own), then move the roots to this
    task's, with the landed schedules and rates copied in (the rows' settings are then the landed rows' to the byte)."""
    if _P2:
        return _P2["OD"]
    from experiments import e4_rkm_offdiag as OD
    from experiments import e4_rkm_bachtis as B
    from experiments import e4_rkm_collapse as C
    OD.install()
    _P2.update(OD=OD, B=B, C=C, OD_ROOT=OD.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT)
    OD.ROOT = B.ROOT = C.ROOT = ROOT
    (ROOT / "pilots").mkdir(parents=True, exist_ok=True)
    for src, dst in ((OFFDIAG_ROOT / "pilots" / "schedule.json", ROOT / "pilots" / "schedule.json"), (OFFDIAG_ROOT / "rates.json", ROOT / "rates.json")):
        if not dst.exists():
            shutil.copy(src, dst)
    return OD


def restore_part2():
    if not _P2:
        return
    OD, B, C = _P2["OD"], _P2["B"], _P2["C"]
    OD.ROOT, B.ROOT, C.ROOT = _P2["OD_ROOT"], _P2["B_ROOT"], _P2["C_ROOT"]
    OD.restore(); _P2.clear()


def cmd_run2(a):
    OD = install_part2()
    # the data regenerate under this root by the same generator and seed; check the spectrum against the landed report before the first row
    C = _P2["C"]; ds, nh = OD.shape_of(a.shape)
    D = C.get_data(ds); top3 = D["cov_eig"][:3].tolist()
    landed = jload(OFFDIAG_ROOT / "data" / "data_report.json")[ds]["cov_eig_top8"][:3]
    assert np.allclose(top3, landed, rtol=1e-9), (top3, landed)
    ns = argparse.Namespace(shape=a.shape, arm=a.arm, seed=a.seed, steps=None, every=None, tag="ft", fresh=False)
    OD.cmd_run(ns)


def realizations_part2():
    """Every finished first-transition realization of the two off-diagonal shapes: the landed rows (results/e4_rkm_offdiag/runs/, pilots and
    ft rows, the Bachtis estimator as the landed analysis applied it) and this task's rows, each with its source root."""
    OD = install_part2()
    rows = []
    for root, src in ((OFFDIAG_ROOT, "landed"), (ROOT, "this_task")):
        OD.ROOT = root
        try:
            for r in OD.my_realizations():
                if r["nh"] == 4000:
                    continue
                r["root"] = src; rows.append(r)
        finally:
            OD.ROOT = ROOT
    return rows


def p2_cells(rows):
    OD = install_part2()
    cells = {}
    for r in rows:
        pf = r["peak_first"]
        if not pf:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}"
        e = cells.setdefault(key, dict(dataset=r["dataset"], arm=r["arm"], nh=r["nh"], n_v=r["n_v"], realizations=[]))
        e["realizations"].append(dict(id=r["id"], seed=r["seed"], source=r["source"], root=r["root"], chi_peak=pf["chi_peak"], chih_peak=pf.get("chih_peak"), chiabs_peak=pf["chiabs_peak"],
                                      under_resolved=OD.under_resolved(pf), w_at_peak=pf["w_at_peak"], w_half=pf["w_half"], step_at_peak=pf["step_at_peak"], tau_peak=pf["tau_peak"],
                                      n_points_in_rise=pf["n_points_in_rise"], seconds=r["seconds"], window=r["window"]))
    for e in cells.values():
        rs = [r for r in e["realizations"] if not r["under_resolved"]]
        e["n"] = len(rs); e["n_under_resolved"] = len(e["realizations"]) - len(rs)
        e["chi_peak"] = OD.gstats([r["chi_peak"] for r in rs]); e["chih_peak"] = OD.gstats([r["chih_peak"] for r in rs if r.get("chih_peak")])
        e["chiabs_peak"] = OD.gstats([r["chiabs_peak"] for r in rs]); e["split_h_over_v"] = OD.gstats([r["chih_peak"] / r["chi_peak"] for r in rs if r.get("chih_peak")])
        e["geomean_vh"] = OD.gstats([math.sqrt(r["chih_peak"] * r["chi_peak"]) for r in rs if r.get("chih_peak")])
        for q in ("w_at_peak", "w_half", "step_at_peak", "tau_peak", "n_points_in_rise"):
            vals = [r[q] for r in rs if r.get(q) is not None]; e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
    return cells


def ratio_of(sa, sb):
    """The swap ratio b / a of two cells' statistics (gstats) with its standard error of the log and the 16 to 84 band."""
    if not sa or not sb:
        return None
    la, lb = math.log(sa["gmean"]), math.log(sb["gmean"]); se = math.sqrt((sa["log_se"] or 0) ** 2 + (sb["log_se"] or 0) ** 2)
    return dict(a=sa["gmean"], b=sb["gmean"], ratio=math.exp(lb - la), log_ratio=lb - la, log_se=se, se_percent=100 * se, band_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)], n_a=sa["n"], n_b=sb["n"])


# ---------------------------------------------------------------------------------------------------------------------
# readers and analysis
# ---------------------------------------------------------------------------------------------------------------------
def ar_fit(g, chi):
    """chi = A / (1 - (s g)^2) fitted on log chi over a 1-D scan of s (A analytic), the spinodal at 1 / s; also the straight line 1 / chi against
    g^2 (its zero) for reference."""
    g = np.asarray(g, float); y = np.log(np.asarray(chi, float))
    def rss_of(S):                                                     # vectorised over a grid of s: the residual of log chi after the analytic A
        d = -np.log(1 - (S[:, None] * g[None, :]) ** 2); a = (y[None, :] - d).mean(1, keepdims=True); return ((y[None, :] - a - d) ** 2).sum(1), a[:, 0]
    S = np.linspace(0.3 / g.max(), 0.999 / g.max(), 400); R, A_ = rss_of(S); i = int(np.argmin(R))
    lo, hi = S[max(i - 1, 0)], S[min(i + 1, S.size - 1)]
    S2 = np.linspace(lo, hi, 200); R2, A2 = rss_of(S2); j = int(np.argmin(R2))
    r, s_, a = float(R2[j]), float(S2[j]), float(A2[j])
    A = np.vstack([np.ones_like(g), g ** 2]).T; c = np.linalg.lstsq(A, 1.0 / np.asarray(chi, float), rcond=None)[0]
    lin = math.sqrt(-c[0] / c[1]) if c[1] < 0 and c[0] > 0 else float("nan")
    return dict(spinodal=1.0 / s_, A=math.exp(a), rss=r, linear_zero=lin)


def onset_readers(rec, layer="h", idx=3):
    """Part 1's readers on one row, along the planted direction of mode 2 (eta_2 on the hidden layer, xi_2 on the visible): R1 the spinodal from
    the AR(1) form chi = A / (1 - (s g_2)^2) fitted on the WITHIN-WELL chi over the points whose chains stay in the mode-1 well (in-well fraction
    above 0.8), with the jackknife over points; R1lin the straight-line zero of 1 / chi against g_2^2 on the same points; R3 the all-sample Binder
    ratio of m_2 crossing 2 (the chains ordering along mode 2); R4 the matrix-exact linear chain's crossing (its mode-2 eigenvalue through 1);
    R5 the escape point (the in-well fraction through 0.5); plus the measured slope factors and the mode-1 state on the in-well points."""
    pts = rec["points"]
    g = np.array([p["mode2"]["g"] for p in pts]); chi = np.array([p[layer]["well"]["chi"][idx] for p in pts]); chiabs = np.array([p[layer]["well"]["chiabs"][idx] for p in pts])
    binder_all = np.array([p[layer]["binder"][idx] for p in pts]); mabs = np.array([p[layer]["m_abs"][idx] for p in pts]); frac = np.array([p["in_well_fraction"] for p in pts])
    chi_all = np.array([p[layer]["chi"][idx] for p in pts])
    order = np.argsort(g); g, chi, chiabs, binder_all, mabs, frac, chi_all = g[order], chi[order], chiabs[order], binder_all[order], mabs[order], frac[order], chi_all[order]
    well = np.where((frac > 0.8) & np.isfinite(chi) & (chi > 0))[0]
    out = dict(onset_R1=float("nan"), onset_R1_se=float("nan"), onset_R1lin=float("nan"), n_well_points=int(well.size))
    if well.size >= 4:
        f = ar_fit(g[well], chi[well]); out["onset_R1"] = f["spinodal"]; out["onset_R1lin"] = f["linear_zero"]; out["ar_A"] = f["A"]
        jk = np.array([ar_fit(np.delete(g[well], k), np.delete(chi[well], k))["spinodal"] for k in range(well.size)])
        out["onset_R1_se"] = float(math.sqrt((jk.size - 1) / jk.size * np.sum((jk - jk.mean()) ** 2)))
    # R3: the all-sample Binder ratio of m_2 crossing 2 from above
    cross = np.where(binder_all < 2.0)[0]; g_binder = float("nan")
    if cross.size and cross[0] > 0:
        j = cross[0]; g_binder = float(g[j - 1] + (binder_all[j - 1] - 2.0) * (g[j] - g[j - 1]) / (binder_all[j - 1] - binder_all[j]))
    # R4: the linear chain's mode-2 eigenvalue through 1
    g_lin = float("nan")
    if "linear" in pts[0]:
        e2 = np.array([p["linear"]["eig_mode2"] for p in pts])[order]
        up = np.where(e2 >= 1.0)[0]
        if up.size and up[0] > 0:
            j = up[0]; g_lin = float(g[j - 1] + (1.0 - e2[j - 1]) * (g[j] - g[j - 1]) / (e2[j] - e2[j - 1]))
        elif e2.size >= 2 and not up.size:
            g_lin = float(g[-2] + (1.0 - e2[-2]) * (g[-1] - g[-2]) / (e2[-1] - e2[-2]))     # extrapolated beyond the scan
    # R5: the escape point, the in-well fraction through 0.5
    g_esc = float("nan"); dn = np.where(frac < 0.5)[0]
    if dn.size and dn[0] > 0:
        j = dn[0]; g_esc = float(g[j - 1] + (frac[j - 1] - 0.5) * (g[j] - g[j - 1]) / (frac[j - 1] - frac[j]))
    elif dn.size:
        g_esc = float(g[0])
    sel = order[well] if well.size else order[:1]
    Sh = float(np.mean([pts[i]["S_h_node"] for i in sel])); Sv = float(np.mean([pts[i]["S_v_node"] for i in sel]))
    m1 = dict(m_v1=float(np.mean([pts[i]["m_v1_node"] for i in sel])), m_h1=float(np.mean([pts[i]["m_h1_node"] for i in sel])),
              frozen_fraction_exact=float(np.mean([pts[i]["frozen_fraction_exact"] for i in sel])))
    fx = [p["linear"] for p in pts if "linear" in p]
    lin_state = dict(S_h_fixed=float(np.mean([q["S_h_fixed"] for q in fx])), S_v_fixed=float(np.mean([q["S_v_fixed"] for q in fx])), m_v1_fixed=float(np.mean([q["m_v1_fixed"] for q in fx])), m_h1_fixed=float(np.mean([q["m_h1_fixed"] for q in fx]))) if fx else {}
    g1_meas = float(np.mean([p["mode1"]["g"] for p in pts]))
    out.update(layer=layer, direction=pts[0]["directions"][idx], binder_R3=g_binder, linear_R4=g_lin, escape_R5=g_esc, S_h_meas=Sh, S_v_meas=Sv, g2_onset_measured_S=1.0 / (Sh * Sv),
               g2_onset_fixed_S=(1.0 / (lin_state["S_h_fixed"] * lin_state["S_v_fixed"])) if lin_state else float("nan"), **m1, **lin_state, g1_meas=g1_meas,
               curve=dict(g=g.tolist(), chi_well=chi.tolist(), chiabs_well=chiabs.tolist(), chi_all=chi_all.tolist(), binder_all=binder_all.tolist(), m_abs=mabs.tolist(), in_well=frac.tolist(),
                          eig2=[p["linear"]["eig_mode2"] for p in pts] if "linear" in pts[0] else None))
    return out


def analyze_part1():
    recs = [jload(p) for p in sorted((ROOT / "part1").glob("*.json"))]
    rows = []
    for r in recs:
        rh = onset_readers(r, "h", 3); rv = onset_readers(r, "v", 3)
        pred = r["prediction_mf"]["g2_onset_mf"]; partr = (r.get("prediction_part_r") or {}).get("cascade_g2_threshold")
        def frac_of(x):
            return (x - 1.0) / (pred - 1.0) if pred > 1 and np.isfinite(x) else float("nan")
        rows.append(dict(id=r["id"], machine=r["machine"], n_v=r["n_v"], n_h=r["n_h"], g1=r["g1"], seed=r["seed"], tag=r.get("tag", ""), n_sweeps=r["protocol"]["n_sweeps"], pred_mf=pred, pred_part_r=partr,
                         pred_measured_S=rh["g2_onset_measured_S"], pred_fixed_S=rh["g2_onset_fixed_S"],
                         onset_h=rh["onset_R1"], onset_h_se=rh["onset_R1_se"], onset_h_lin=rh["onset_R1lin"], onset_v=rv["onset_R1"], onset_v_se=rv["onset_R1_se"], n_well_points=rh["n_well_points"],
                         binder_h=rh["binder_R3"], linear_R4=rh["linear_R4"], escape_R5=rh["escape_R5"],
                         S_h_meas=rh["S_h_meas"], S_v_meas=rh["S_v_meas"], S_h_mf=r["prediction_mf"]["S_h"], S_v_mf=r["prediction_mf"]["S_v"], S_h_fixed=rh.get("S_h_fixed"), S_v_fixed=rh.get("S_v_fixed"),
                         m_v1=rh["m_v1"], m_h1=rh["m_h1"], m_v1_mf=r["prediction_mf"]["m_v1"], m_h1_mf=r["prediction_mf"]["m_h1"], m_v1_fixed=rh.get("m_v1_fixed"), m_h1_fixed=rh.get("m_h1_fixed"), frozen_fraction=rh["frozen_fraction_exact"],
                         g1_meas=rh["g1_meas"], dev_R1_mf=rh["onset_R1"] - pred, dev_R4_mf=rh["linear_R4"] - pred, dev_R5_mf=rh["escape_R5"] - pred, dev_R1_R4=rh["onset_R1"] - rh["linear_R4"], dev_R5_R1=rh["escape_R5"] - rh["onset_R1"],
                         dev_R5_part_r=(rh["escape_R5"] - partr) if partr else float("nan"), shift_fraction_R1=frac_of(rh["onset_R1"]), shift_fraction_R5=frac_of(rh["escape_R5"]), shift_fraction_R4=frac_of(rh["linear_R4"]),
                         seconds=r["seconds"], n_points=len(r["points"]), curve_h=rh["curve"], curve_v=rv["curve"]))
    cells = {}
    for row in rows:
        cells.setdefault((row["machine"], row["n_v"], row["n_h"], row["g1"], row["tag"]), []).append(row)
    summary = []
    for key, rs in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][3], kv[0][1], kv[0][4])):
        def m(k):
            v = np.array([r[k] for r in rs], float); v = v[np.isfinite(v)]; return float(v.mean()) if v.size else float("nan")
        def sd(k):
            v = np.array([r[k] for r in rs], float); v = v[np.isfinite(v)]; return float(v.std(ddof=1)) if v.size > 1 else float("nan")
        on = m("onset_h"); r4 = m("linear_R4"); r5 = m("escape_R5"); pred = rs[0]["pred_mf"]
        summary.append(dict(machine=key[0], n_v=key[1], n_h=key[2], g1=key[3], tag=key[4], n_sweeps=rs[0]["n_sweeps"], n=int(np.isfinite([r["onset_h"] for r in rs]).sum()), n_rows=len(rs),
                            pred_mf=pred, pred_part_r=rs[0]["pred_part_r"], pred_measured_S_mean=m("pred_measured_S"), pred_fixed_S_mean=m("pred_fixed_S"),
                            onset_h_mean=on, onset_h_sd=sd("onset_h"), onset_h_lin_mean=m("onset_h_lin"), onset_v_mean=m("onset_v"), linear_R4_mean=r4, linear_R4_sd=sd("linear_R4"), escape_R5_mean=r5, escape_R5_sd=sd("escape_R5"), binder_R3_mean=m("binder_h"),
                            dev_R1_mf=on - pred, dev_R4_mf=r4 - pred, dev_R5_mf=r5 - pred, dev_R1_R4=on - r4, dev_R5_R1=r5 - on, dev_R5_part_r=m("dev_R5_part_r"),
                            shift_fraction_R1=m("shift_fraction_R1"), shift_fraction_R4=m("shift_fraction_R4"), shift_fraction_R5=m("shift_fraction_R5"),
                            S_h_meas=m("S_h_meas"), S_v_meas=m("S_v_meas"), S_h_mf=rs[0]["S_h_mf"], S_v_mf=rs[0]["S_v_mf"], S_h_fixed=m("S_h_fixed"), S_v_fixed=m("S_v_fixed"),
                            m_v1=m("m_v1"), m_h1=m("m_h1"), m_v1_mf=rs[0]["m_v1_mf"], m_h1_mf=rs[0]["m_h1_mf"], m_v1_fixed=m("m_v1_fixed"), m_h1_fixed=m("m_h1_fixed"),
                            clause_P1a_R1_within_0p03_of_mf=bool(np.isfinite(on) and abs(on - pred) <= 0.03), clause_P1c_R4_within_0p1_of_R1=bool(np.isfinite(on) and np.isfinite(r4) and abs(on - r4) <= 0.1),
                            clause_P1d_escape_0p3_below_R1=bool(np.isfinite(on) and np.isfinite(r5) and (on - r5) >= 0.3)))
    return rows, summary


def analyze_part2():
    OD = install_part2()
    rows = realizations_part2(); cells = p2_cells(rows)
    (ROOT / "part2").mkdir(exist_ok=True)
    for r in rows:
        jdump({k: v for k, v in r.items() if k != "_curve"}, ROOT / "part2" / f"{r['id']}.json")
    res = dict(cells=cells, ratios={}, laws={})
    for arm in P2_ARMS:
        ea = cells.get(f"planted500_{arm}_nh2000"); eb = cells.get(f"planted2000_{arm}_nh500")
        if not (ea and eb):
            continue
        res["ratios"][arm] = dict(visible=ratio_of(ea["chi_peak"], eb["chi_peak"]), hidden=ratio_of(ea["chih_peak"], eb["chih_peak"]), connected=ratio_of(ea["chiabs_peak"], eb["chiabs_peak"]),
                                  geomean=ratio_of(ea["geomean_vh"], eb["geomean_vh"]), split_a=ea["split_h_over_v"], split_b=eb["split_h_over_v"],
                                  offdiag_reader=OD.offdiag_ratio(ea["chi_peak"], eb["chi_peak"]))
    return rows, res


def cmd_analyze(a):
    rows1, summary1 = analyze_part1() if (ROOT / "part1").exists() else ([], [])
    rows2, res2 = analyze_part2()
    restore_part2()
    dec = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    out = dict(generated=utcnow(), part1=dict(rows=[{k: v for k, v in r.items() if not k.startswith("curve")} for r in rows1], cells=summary1), part2=res2)
    # the declared clauses
    cl = {}
    if summary1:
        main = [c for c in summary1 if c["n"] > 0 and not c["tag"] and (c["n_v"], c["n_h"]) in ((500, 2000), (2000, 500), (1000, 1000))]
        for mach in ("probit", "rbm"):
            cs = [c for c in main if c["machine"] == mach]
            cl[f"P1a_{mach}_R1_within_0p03_of_mf_cells"] = f"{sum(c['clause_P1a_R1_within_0p03_of_mf'] for c in cs)} of {len(cs)}"
            cl[f"P1c_{mach}_R4_within_0p1_of_R1_cells"] = f"{sum(c['clause_P1c_R4_within_0p1_of_R1'] for c in cs)} of {len(cs)}"
            cl[f"P1d_{mach}_escape_0p3_below_R1_cells_g1_ge_1p5"] = f"{sum(c['clause_P1d_escape_0p3_below_R1'] for c in cs if c['g1'] >= 1.5)} of {len([c for c in cs if c['g1'] >= 1.5])}"
            cl[f"P1_{mach}_shift_fraction_R1_mean"] = float(np.nanmean([c["shift_fraction_R1"] for c in cs])) if cs else None
            cl[f"P1_{mach}_shift_fraction_R5_mean"] = float(np.nanmean([c["shift_fraction_R5"] for c in cs])) if cs else None
            cl[f"P1_{mach}_dev_R5_part_r_mean"] = float(np.nanmean([c["dev_R5_part_r"] for c in cs])) if cs else None
        ex = {c["tag"] or f"{c['n_v']}x{c['n_h']}": dict(escape_R5=c["escape_R5_mean"], onset_R1=c["onset_h_mean"], linear_R4=c["linear_R4_mean"]) for c in summary1 if c["tag"] or (c["n_v"], c["n_h"]) in ((4000, 1000), (1000, 4000))}
        if ex:
            cl["P1e_extras"] = ex
    for arm, label in (("paper", "circuit"), ("rbm_pcd", "rbm")):
        r = res2["ratios"].get(arm)
        if r and r["visible"]:
            target = 1.64 if arm == "paper" else 1.34
            cl[f"P2_{label}_ratio"] = r["visible"]["ratio"]; cl[f"P2_{label}_ratio_se_percent"] = r["visible"]["se_percent"]
            cl[f"P2_{label}_within_0p05_of_{target}"] = bool(abs(r["visible"]["ratio"] - target) <= 0.05)
            cl[f"P2_{label}_n"] = [r["visible"]["n_a"], r["visible"]["n_b"]]
    out["clauses"] = cl
    jdump(out, ROOT / "analysis.json")
    write_tables(out)
    print(json.dumps(cl, indent=1))


def fmt(x, f="{:.3f}"):
    try:
        return f.format(x) if x is not None and np.isfinite(x) else "-"
    except TypeError:
        return "-"


def write_tables(out):
    L = ["# Part 1: the second-mode threshold, static (part1/*.json, analysis.json part1)", "",
         "Gain g: the renormalised round-trip gain of a mode (its bare w_eff^2 along the top singular vector of the matrix with the other planted mode removed, over sqrt((1 + D_h^2)(1 + D_v^2)) on the probit machine and over 1 / (r_h r_v) on the RBM). "
         "R1: the spinodal from the within-well AR(1) fit chi_2 = A / (1 - (s g_2)^2) along eta_2 (hidden; the visible along xi_2 beside) on the points whose chains stay in the mode-1 well; R4: the matrix-exact linear chain's crossing; R5: the escape point (in-well fraction through 0.5); R3: the all-sample Binder ratio of m_2 through 2. "
         "Predictions: MF = 1 / (S_h S_v) at the uniform mean-field fixed point of g_1 (Part R eq. 5.1, evaluated with the exact probit slope factor); fixed-S = 1 / (S_h S_v) at the deterministic per-node fixed point on the realized matrix; measured-S = the same from the chains' sign-folded per-node means; Part R = results/e4_rkm_theory/predictions.json (its probit slope factors carry half the exponent).", "",
         "| machine | N_v | N_h | g_1 | rows | MF pred | Part R | fixed-S pred | measured-S pred | spinodal R1 (h) mean +- sd | R1 (v) | linear R4 +- sd | escape R5 +- sd | Binder R3 | R1 - MF | R4 - MF | R1 - R4 | R5 - R1 | R5 - Part R | shift fraction R1, R4, R5 | S_h, S_v meas (fixed) (MF) | m_v1, m_h1 meas (fixed) (MF) | P1a | P1c | P1d |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in out["part1"]["cells"]:
        L.append(f"| {c['machine']} | {c['n_v']} | {c['n_h']} | {c['g1']:.1f}{(' ' + c['tag']) if c['tag'] else ''} | {c['n_rows']} | {c['pred_mf']:.3f} | {fmt(c['pred_part_r'])} | {fmt(c['pred_fixed_S_mean'])} | {fmt(c['pred_measured_S_mean'])} | {fmt(c['onset_h_mean'])} +- {fmt(c['onset_h_sd'])} | {fmt(c['onset_v_mean'])} | "
                 f"{fmt(c['linear_R4_mean'])} +- {fmt(c['linear_R4_sd'])} | {fmt(c['escape_R5_mean'])} +- {fmt(c['escape_R5_sd'])} | {fmt(c['binder_R3_mean'])} | {fmt(c['dev_R1_mf'], '{:+.3f}')} | {fmt(c['dev_R4_mf'], '{:+.3f}')} | {fmt(c['dev_R1_R4'], '{:+.3f}')} | {fmt(c['dev_R5_R1'], '{:+.3f}')} | {fmt(c['dev_R5_part_r'], '{:+.3f}')} | "
                 f"{fmt(c['shift_fraction_R1'], '{:.2f}')}, {fmt(c['shift_fraction_R4'], '{:.2f}')}, {fmt(c['shift_fraction_R5'], '{:.2f}')} | {c['S_h_meas']:.3f}, {c['S_v_meas']:.3f} ({fmt(c['S_h_fixed'])}, {fmt(c['S_v_fixed'])}) ({c['S_h_mf']:.3f}, {c['S_v_mf']:.3f}) | "
                 f"{c['m_v1']:.3f}, {c['m_h1']:.3f} ({fmt(c['m_v1_fixed'])}, {fmt(c['m_h1_fixed'])}) ({c['m_v1_mf']:.3f}, {c['m_h1_mf']:.3f}) | {'MET' if c['clause_P1a_R1_within_0p03_of_mf'] else 'not met'} | {'MET' if c['clause_P1c_R4_within_0p1_of_R1'] else 'not met'} | {'MET' if c['clause_P1d_escape_0p3_below_R1'] else 'not met'} |")
    L += ["", "Per row:", "", "| id | g_1 meas | MF pred | R1 h +- se (well points) | R1 lin h | R1 v | R4 | R5 | R3 | S_h, S_v meas | frozen fraction | points | s |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["part1"]["rows"]:
        L.append(f"| {r['id']} | {r['g1_meas']:.3f} | {r['pred_mf']:.3f} | {fmt(r['onset_h'])} +- {fmt(r['onset_h_se'])} ({r['n_well_points']}) | {fmt(r['onset_h_lin'])} | {fmt(r['onset_v'])} | {fmt(r['linear_R4'])} | {fmt(r['escape_R5'])} | {fmt(r['binder_h'])} | {r['S_h_meas']:.3f}, {r['S_v_meas']:.3f} | {r['frozen_fraction']:.3f} | {r['n_points']} | {r['seconds']:.0f} |")
    L += ["", "# Part 2: the swap test at N 1000 (part2/*.json, analysis.json part2; the landed realizations of results/e4_rkm_offdiag/ beside this task's)", "",
          "| machine | N_v | N_h | n | visible peaks (realizations) | gmean | log sd | hidden peaks | gmean | split chi^h / chi | connected chiabs gmean | geomean(v, h) | w_eff at the peak | step at the peak |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, e in sorted(out["part2"]["cells"].items()):
        c, h = e["chi_peak"], e["chih_peak"]
        if not c:
            continue
        L.append(f"| {e['arm']} | {e['n_v']} | {e['nh']} | {e['n']} | {', '.join(f'{v:.1f}' for v in c['values'])} | {c['gmean']:.2f} | {fmt(c['log_sd'])} | {', '.join(f'{v:.1f}' for v in h['values']) if h else '-'} | {fmt(h and h['gmean'], '{:.2f}')} | "
                 f"{fmt(e['split_h_over_v'] and e['split_h_over_v']['gmean'])} | {fmt(e['chiabs_peak'] and e['chiabs_peak']['gmean'], '{:.2f}')} | {fmt(e['geomean_vh'] and e['geomean_vh']['gmean'], '{:.2f}')} | {fmt(e['w_at_peak_mean'])} | {fmt(e['step_at_peak_mean'], '{:.0f}')} |")
    L += ["", "| machine | quantity | (500, 2000) | (2000, 500) | ratio b / a | se of the ratio (percent) | 16 to 84 | n |", "|---|---|---|---|---|---|---|---|"]
    for arm, r in out["part2"]["ratios"].items():
        for q in ("visible", "hidden", "connected", "geomean"):
            x = r[q]
            if x:
                L.append(f"| {arm} | {q} | {x['a']:.2f} | {x['b']:.2f} | {x['ratio']:.3f} | {x['se_percent']:.1f} | {x['band_16_84'][0]:.3f} to {x['band_16_84'][1]:.3f} | {x['n_a']}, {x['n_b']} |")
    L += ["", "# Clauses", "", "```", json.dumps(out["clauses"], indent=1), "```"]
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    out = jload(ROOT / "analysis.json")
    rows1, _ = analyze_part1() if (ROOT / "part1").exists() else ([], [])
    g1s = sorted({r["g1"] for r in rows1 if not r["tag"]}) if rows1 else []
    if g1s:
        machines = ["probit", "rbm"]
        cols = {(500, 2000): "C0", (1000, 1000): "C2", (2000, 500): "C3"}
        fig, ax = plt.subplots(len(machines), len(g1s), figsize=(5.4 * len(g1s), 4.4 * len(machines)), squeeze=False)
        for i, mch in enumerate(machines):
            for j, g1 in enumerate(g1s):
                A = ax[i, j]; drawn = set(); pr = None
                for r in rows1:
                    if r["machine"] != mch or r["g1"] != g1 or r["tag"] or (r["n_v"], r["n_h"]) not in cols:
                        continue
                    pr = r; col = cols[(r["n_v"], r["n_h"])]; lab = f"({r['n_v']}, {r['n_h']})" if (r["n_v"], r["n_h"]) not in drawn else None; drawn.add((r["n_v"], r["n_h"]))
                    c = r["curve_h"]; g = np.array(c["g"]); cw = np.array(c["chi_well"], float); fw = np.array(c["in_well"])
                    A.plot(g, cw, "o-", ms=3, lw=0.8, color=col, alpha=0.85, label=lab)
                    A.plot(g, 1 + 0 * g, lw=0)
                    A.plot(g, np.array(c["chi_all"]), ".", ms=2, color=col, alpha=0.35)
                    A.plot(g, 10 ** (fw * 2 - 1), ":", lw=0.9, color=col, alpha=0.7)
                    if np.isfinite(r["escape_R5"]):
                        A.axvline(r["escape_R5"], color=col, ls="-", lw=0.6, alpha=0.5)
                    if np.isfinite(r["linear_R4"]):
                        A.axvline(r["linear_R4"], color=col, ls="-.", lw=0.6, alpha=0.5)
                if pr:
                    A.axvline(pr["pred_mf"], color="k", ls="--", lw=1.2, label=f"uniform mean field 1 / (S_h S_v) = {pr['pred_mf']:.2f}")
                    if pr["pred_part_r"]:
                        A.axvline(pr["pred_part_r"], color="gray", ls="--", lw=0.8, label=f"Part R's number {pr['pred_part_r']:.2f}")
                    A.axvline(1.0, color="gray", ls=":", lw=0.8, label="g_2 = 1 (no shift)")
                A.set_yscale("log"); A.set_title(f"{'probit two-temperature machine' if mch == 'probit' else 'ordinary RBM'}, mode 1 at g_1 = {g1:.1f}", fontsize=9)
                A.set_xlabel("second mode's renormalised gain g_2"); A.set_ylabel("chi along eta_2 (hidden): within-well (circles), all samples (dots);\ndotted: 10^(2 f - 1), f the in-well fraction", fontsize=8); A.legend(fontsize=7, loc="upper left")
        fig.suptitle("Part 1: the second mode's susceptibility in the state ordered along mode 1\n(solid vertical lines: escape point R5; dash-dot: the linear chain's spinodal R4; black dashed: the uniform mean field; grey dashed: Part R's number)", fontsize=10)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_second_mode_curves.png", dpi=120); plt.close(fig)
        # 2. thresholds against the prediction
        fig, ax = plt.subplots(1, 3, figsize=(16, 5.2))
        panels = (("pred_mf", "onset_h", "spinodal R1 (within-well AR fit) against the uniform mean field 1 / (S_h S_v)"), ("linear_R4", "onset_h", "spinodal R1 against the matrix-exact linear chain R4"), ("pred_mf", "escape_R5", "escape point R5 against the uniform mean field"))
        for A, (kx, ky, title) in zip(ax, panels):
            xs = []
            for mch, mk in (("probit", "o"), ("rbm", "s")):
                for r in rows1:
                    if r["machine"] != mch or r["tag"] or (r["n_v"], r["n_h"]) not in cols or not (np.isfinite(r[kx]) and np.isfinite(r[ky])):
                        continue
                    yerr = r["onset_h_se"] if ky == "onset_h" and np.isfinite(r["onset_h_se"]) else None
                    A.errorbar(r[kx], r[ky], yerr=yerr, fmt=mk, color=cols[(r["n_v"], r["n_h"])], ms=5, alpha=0.8, capsize=2); xs += [r[kx], r[ky]]
            if xs:
                lim = [0.9, max(xs) * 1.05]; A.plot(lim, lim, "k-", lw=1, label="measured = predicted"); A.fill_between(lim, [l - 0.03 for l in lim], [l + 0.03 for l in lim], color="k", alpha=0.08, label="declared band 0.03")
            names = dict(pred_mf="uniform mean field 1 / (S_h S_v)", linear_R4="matrix-exact linear chain R4", onset_h="measured spinodal R1 (within-well fit)", escape_R5="measured escape point R5")
            A.set_xlabel(f"predicted g_2: {names[kx]}"); A.set_ylabel(f"{names[ky]}"); A.set_title(title, fontsize=8); A.legend(fontsize=8, loc="upper left")
        fig.suptitle("Part 1: circles probit two-temperature machine, squares ordinary RBM; (500, 2000) blue, (1000, 1000) green, (2000, 500) red; g_1 1.2, 1.5, 2.0 left to right along each colour", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_threshold_vs_prediction.png", dpi=120); plt.close(fig)
        # 2b. the shift fractions (x - 1) / (MF - 1) per cell against g_1 for the three readers, both machines
        _, cells1 = analyze_part1()
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for A, mch in zip(ax, ("probit", "rbm")):
            for key, mk, lab in (("shift_fraction_R4", "D", "linear chain spinodal R4"), ("shift_fraction_R1", "o", "within-well fit spinodal R1"), ("shift_fraction_R5", "s", "escape point R5")):
                for c in cells1:
                    if c["machine"] != mch or c["tag"] or (c["n_v"], c["n_h"]) not in cols or not np.isfinite(c[key]):
                        continue
                    A.plot(c["g1"] + {"shift_fraction_R4": -0.02, "shift_fraction_R1": 0.0, "shift_fraction_R5": 0.02}[key], c[key], mk, color=cols[(c["n_v"], c["n_h"])], ms=7, alpha=0.85, mfc="none" if key == "shift_fraction_R5" else cols[(c["n_v"], c["n_h"])])
                A.plot([], [], mk, color="k", label=lab, mfc="none" if key == "shift_fraction_R5" else "k")
            for c in cells1:
                if c["machine"] == mch and not c["tag"] and (c["n_v"], c["n_h"]) in cols and c["pred_part_r"]:
                    A.plot(c["g1"], (c["pred_part_r"] - 1) / (c["pred_mf"] - 1), "_", color="gray", ms=14, mew=1.5)
            A.axhline(1.0, color="k", ls="--", lw=1, label="uniform mean field (fraction 1)"); A.axhline(0.0, color="gray", ls=":", lw=0.8, label="no shift (fraction 0)")
            A.plot([], [], "_", color="gray", ms=14, mew=1.5, label="Part R's number")
            A.set_xlabel("mode 1's gain g_1"); A.set_xticks([1.2, 1.5, 2.0]); A.set_title("probit two-temperature machine" if mch == "probit" else "ordinary RBM", fontsize=10); A.legend(fontsize=7, loc="upper right")
        ax[0].set_ylabel("shift fraction (g_2 onset - 1) / (mean-field onset - 1)")
        fig.suptitle("Part 1: how much of the mean-field shift of the second onset is realized; (500, 2000) blue, (1000, 1000) green, (2000, 500) red", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_shift_fractions.png", dpi=120); plt.close(fig)
    # 3. Part 2, the Fig. 1 candidate: visible and hidden peaks per realization on the swapped pair, both machines
    cells = out["part2"]["cells"]
    if cells:
        fig, ax = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        for A, arm, title in ((ax[0], "paper", "binarized Kirchhoff machine (two temperatures from the wiring)"), (ax[1], "rbm_pcd", "ordinary one-temperature RBM")):
            xs = {("planted500", 2000): 0, ("planted2000", 500): 1}
            for k, e in cells.items():
                if e["arm"] != arm or (e["dataset"], e["nh"]) not in xs:
                    continue
                x0 = xs[(e["dataset"], e["nh"])]
                for r in e["realizations"]:
                    A.plot(x0 - 0.12 + 0.02 * (r["seed"] % 6) / 6, r["chi_peak"], "o", color="C0", ms=5, alpha=0.7, mfc="none" if r["under_resolved"] else "C0")
                    if r.get("chih_peak"):
                        A.plot(x0 + 0.12 + 0.02 * (r["seed"] % 6) / 6, r["chih_peak"], "s", color="C3", ms=5, alpha=0.7, mfc="none" if r["under_resolved"] else "C3")
                if e["chi_peak"]:
                    A.errorbar([x0 - 0.1], [e["chi_peak"]["gmean"]], yerr=[e["chi_peak"]["gmean"] * (e["chi_peak"]["log_se"] or 0)], fmt="_", color="k", ms=18, capsize=4, lw=1.5)
                if e["chih_peak"]:
                    A.errorbar([x0 + 0.14], [e["chih_peak"]["gmean"]], yerr=[e["chih_peak"]["gmean"] * (e["chih_peak"]["log_se"] or 0)], fmt="_", color="k", ms=18, capsize=4, lw=1.5)
            r = out["part2"]["ratios"].get(arm, {})
            if r and r.get("visible"):
                A.set_title(f"{title}\nvisible swap ratio {r['visible']['ratio']:.2f} +- {r['visible']['se_percent']:.1f} percent (n {r['visible']['n_a']}, {r['visible']['n_b']}); hidden {r['hidden']['ratio']:.2f}", fontsize=9)
            A.set_xticks([0, 1]); A.set_xticklabels(["(N_v, N_h) = (500, 2000)", "(N_v, N_h) = (2000, 500)"]); A.set_ylabel("first-transition susceptibility peak (N_v chi_v, N_h chi_h)")
            A.plot([], [], "o", color="C0", label="visible layer, per realization"); A.plot([], [], "s", color="C3", label="hidden layer, per realization"); A.plot([], [], "_", color="k", ms=14, label="geometric mean +- se"); A.legend(fontsize=8)
        fig.suptitle("Part 2: the swap test at N = sqrt(N_v N_h) = 1000 (Bachtis's variable predicts equal peaks on the two shapes)", fontsize=10)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_swap_test.png", dpi=120); plt.close(fig)
    print("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# theory, declaration, plan, coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_theory(a):
    rows = []
    for (m, nv, nh, bh, bv) in P1_SHAPES:
        for g1 in G1_VALUES:
            p = mf_prediction(m, nv, nh, bh, bv, g1); pr = part_r_threshold(m, nv, nh, g1)
            p["part_r"] = pr; p["grid_coarse"] = coarse_grid(p["g2_onset_mf"]); p["n_points"] = len(p["grid_coarse"]) + int(round(2 * DENSE_HALF / GRID_STEP)) + 1
            rows.append(p)
            print(f"{m:6s} ({nv:4d}, {nh:4d}) g1 {g1:.1f}: m_v1 {p['m_v1']:.3f} m_h1 {p['m_h1']:.3f} S_h {p['S_h']:.3f} S_v {p['S_v']:.3f} -> g2 onset {p['g2_onset_mf']:.3f} (Part R {pr['cascade_g2_threshold'] if pr else float('nan'):.3f}) frozen {p['frozen_fraction_mode']:.3f} points {p['n_points']}")
    jdump(dict(rows=rows, generated=utcnow(), notes=["g is the renormalised round-trip gain K_h K_v (Part R eq. 1.3); the predicted second onset is 1 / (S_h S_v) at the uniform mean-field fixed point along mode 1 (Part R eq. 5.1)",
                                                   "the grid per row: a coarse pass of N_COARSE points from g_2 1.0 to the prediction + GRID_HALF, then a GRID_STEP pass over the escape point +- DENSE_HALF and over the prediction +- GRID_HALF (the latter dropped when every chain has escaped more than 0.3 below it)"]), ROOT / "predictions.json")


def cmd_declare(a):
    cmd_theory(a)
    th = jload(ROOT / "predictions.json")["rows"]
    landed = jload(OFFDIAG_ROOT / "first_transition.json")
    d = dict(
        declared_at=utcnow(), task="clln-e4-fss-prl", base="main 6b9f8ca6 (branch scout/clln-e4-fss-prl); the fss driver experiments/e4_fss_theory.py (static protocol, chains, readers), the off-diagonal driver experiments/e4_rkm_offdiag.py (rows, schedules, estimator), Part R's predictions results/e4_rkm_theory/predictions.json",
        part1=dict(
            question="does the second planted mode order where the two-temperature mean field says, g_2 S_h S_v = 1 (Part R section 5, eq. 5.1), with S_h and S_v the slope factors of the two layers in the state ordered along mode 1; and the ordinary RBM at its one-temperature analogue",
            rows="P1_SHAPES x G1_VALUES x P1_SEEDS: (500, 2000), (2000, 500), (1000, 1000) on the probit two-temperature machine at beta 0.1 and on the ordinary RBM (Bachtis init), mode 1 at renormalised gain g_1 1.2, 1.5, 2.0, seeds 0 to 2 (54 rows); extras (cut-able, last): the (2000, 500) probit g_1 1.5 seed 0 row at 1200 sweeps (tag t1200) and the probit g_1 1.5 seed 0 rows at (4000, 1000) and (1000, 4000)",
            matrix="W = Z + lam_1 xi_1 eta_1^T / sqrt(N_v N_h) + lam_2 xi_2 eta_2^T / sqrt(N_v N_h); Z the fss bulk (sigma0 1e-3 S for the probit, 0.632 / (sqrt N_v + sqrt N_h) for the RBM); xi_2 = xi_1 h_v, eta_2 = eta_1 h_h with balanced sign vectors (the modes exactly orthogonal on both layers); lam_1 set by a bracketed secant so that mode 1's renormalised gain is g_1 with mode 2 absent, then lam_2 per point so that mode 2's gain is the grid value",
            gain="a mode's gain is read on the matrix with the OTHER planted mode removed exactly (W - lam_other P_other, the bulk kept): the fss driver's bare two-sweep gain w_eff^2 along that matrix's top singular vector, over sqrt((1 + D_h^2)(1 + D_v^2)) (probit) or times r_h r_v (RBM) (Part R eq. 1.3: g = K_h K_v; the first mode's onset reads 1.00 to 1.02 in this variable, Part AA); on the full W the two planted singular vectors mix where the singular values cross, which is why the per-mode matrix is used",
            grid="pass 1: 20 points evenly spaced in g_2 from 1.0 to the mean-field prediction + 0.24 (the region from no shift to the mean field); pass 2: the 0.02 grid over the escape point found in pass 1 +- 0.20 (clipped at 1.0), and the brief's 0.02 window over the prediction +- 0.24 unless every chain has escaped more than 0.3 below that window (then the clause is decided by pass 1)",
            chains="128 block-Gibbs chains per point started along xi_1 at m0 0.68 (the fss static scan's Bachtis protocol: 300 sweeps, the first 75 burnt; the mode-1 start because the question is the stability of the mode-1 ordered state, which from random starts would be replaced by the mode-2 state wherever g_2 > g_1); torch float32, one thread",
            observables="per point and layer along four directions (mode 1's singular vector, xi_1 / eta_1, mode 2's singular vector, xi_2 / eta_2): chi = N var m, the connected chiabs, <m>, <|m|>, the Binder ratio, the integrated autocorrelation time, over ALL kept samples and over the IN-WELL samples (sweeps whose visible magnetization along xi_1 exceeds half the mean-field mode-1 value, either sign); the in-well fraction; the per-node time means of both layers over the in-well samples, sign-folded per sample by the sign along xi_1, hence the per-node slope factors (Part AF: probit exp(-(erfinv m_i)^2), logistic E sech^2 over the paramagnetic value) and the exact frozen fraction; the linear chain's eigenvalues at the deterministic per-node fixed point on the mode-1 branch (mode 2 projected out)",
            pilot_probes="before this declaration, seed 0 of (2000, 500) on both machines at g_1 1.2 and 1.5 and (1000, 1000) probit at g_1 1.2 were probed at 5 to 7 coarse g_2 values with the sampler (pilot_probe_*.txt, results kept): the chains leave the mode-1 state far below the uniform mean field (probit (2000, 500) g_1 1.5: the in-well fraction 0.98 at g_2 2.2, 0.45 at 2.5, 0.05 at 2.8, 0 at 3.1 against the mean field 3.85 and the linear chain's eigenvalue through 1 at about 3.2; g_1 1.2: escape between 1.2 and 1.3 against 1.77 and about 1.62; RBM g_1 1.5: escape between 2.0 and 2.6 against 3.77 and about 3.3), which is why the readers below separate the within-well spinodal from the escape point; the first draft's readers (a connected-chiabs peak and a 1 / chi line over all samples) were replaced before any row of the plan ran",
            readers=dict(R1="PRIMARY for the mean-field clause: the SPINODAL of the mode-1 state from the within-well AR(1) form chi_2 = A / (1 - (s g_2)^2) (Part R eq. 4.1 with the gain g_2 S_h S_v) fitted on log chi along eta_2 (hidden; xi_2 on the visible beside) over the points whose in-well fraction exceeds 0.8, the spinodal at 1 / s, the standard error by the jackknife over points; R1lin the straight line 1 / chi against g_2^2 on the same points (reference)",
                         R3="the all-sample Binder ratio of m_2 crossing 2 from above (the chains ordering along mode 2; an escape marker)",
                         R4="the matrix-exact linear chain's spinodal: the mode-2 eigenvalue of the linearised two-step map at the deterministic per-node mean-field fixed point on the mode-1 branch of the realized W (the per-node slope factors, the bulk's Gaussian smoothing and its coherent loop included; the analogue of the width scouts' full reduced chain, which carries one mode and does not apply)",
                         R5="the ESCAPE point: the in-well fraction of the sampled sweeps through 0.5 (the g_2 at which the chains started in the mode-1 state have left it within the protocol's 300 sweeps)"),
            predictions=dict(
                P1a="the brief's clause, PROBIT: the spinodal R1 (the mean over the 3 realizations of a cell) lies within 0.03 in g_2 of the uniform mean-field threshold 1 / (S_h S_v) at the fixed point of g_1 (predictions.json g2_onset_mf: 1.770 / 3.852 / 12.57 at g_1 1.2 / 1.5 / 2.0 on the off-diagonal shapes, 1.765 / 3.777 / 11.52 at (1000, 1000); eq. 5.1 with the exact probit slope factor S = exp(-(erfinv m)^2)); EXPECTED from the probes: NOT MET in every cell, the spinodal sitting 0.1 to 0.7 below the mean field at g_1 1.2 and 1.5 (further at 2.0)",
                P1b="the same clause on the RBM against its one-temperature analogue (predictions.json: 1.764 / 3.766 / 11.42 off the diagonal, 1.752 / 3.627 / 9.99 at (1000, 1000); these equal Part R's RBM numbers to the digit); EXPECTED: not met",
                P1c="the matrix-exact linear chain R4 lies within 0.1 of the spinodal R1 in every cell of both machines (the two-temperature mean field is right once the realized per-node fixed point and the bulk's loop are in); the uniform mean field misses R4 by the two identified pieces, the realized fixed point's lower magnetization (fixed-S pred, 1 / (S_h S_v) at the per-node fixed point: about 3.53 at (2000, 500) g_1 1.5) and the coherent loop (R4 about 3.2 there)",
                P1d="the ESCAPE precedes the spinodal: at g_1 1.5 and 2.0 the escape point R5 lies at least 0.3 below R1 on every N 1000 cell of both machines (probe: 2.5 against about 3.0 to 3.2 at (2000, 500) probit g_1 1.5); at g_1 1.2 the mode-1 state at N 1000 holds only while mode 2 is the weaker mode (R5 within 0.15 of g_1: 1.2 to 1.35)",
                P1e="the extras: the escape point is activated, so (i) at 1200 sweeps (t1200) R5 lies below the 300-sweep value by less than 0.15 (a logarithmic dependence on the time) and (ii) at (4000, 1000) and (1000, 4000) R5 lies above the N 1000 shapes' value at g_1 1.5 by at least 0.1 (the barrier grows with the size), the spinodals R1 and R4 within 0.1 of the N 1000 ones (the mean field is size-free)",
                part_r_note="Part R's predictions.json carries cascade_g2_threshold 1.33 / 1.96 / 3.55 for the probit machines; these use S = exp(-x^2 / 2) with x = erfinv(m) where the mean slope of the probit comparator over the Gaussian bulk is exp(-x^2) (the derivation's own eq. 5.1 text is right, its a_h is the erf argument times sqrt 2 and was inserted into the Gaussian formula as the field amplitude); the RBM numbers agree. The probe at (2000, 500) g_1 1.5 already excludes 1.96 as the spinodal (98 percent of the chains in the mode-1 well at g_2 2.2 with chi_2 2.9). The report tests P1a against the corrected number and records R5 - Part R beside (Part R's numbers happen to fall near the escape points: 1.33 against 1.2 to 1.3 and 1.96 against 2.5 in the probes)",
                alternative="(a) the mean field as stated: R1 within 0.03 of 1 / (S_h S_v) on the probit machine (the probes exclude it at g_1 1.5); (b) no shift at all: the onset at g_2 1.00 to 1.02 (excluded by the probes: 98 percent in the well at 2.2 for g_1 1.5); (c) the shift smaller than the mean field, as the real-data rows of Part AF read: the probes put both the spinodal (R1, R4) and the escape (R5) there, with the shift fraction (x - 1) / (MF - 1) about 0.75 for R4 and 0.5 for R5 at g_1 1.5",
                what_overturns="P1c fails if any cell's R4 misses R1 by more than 0.1 with R1's jackknife se under 0.05 and the realized mode-1 state at the per-node fixed point (m within 0.02): the linear chain would then not be the right description of the spinodal; P1d fails if a g_1 1.5 cell shows the escape within 0.3 of the spinodal at N 1000 (the escape would be the spinodal's own finite-size rounding, not activated); P1e(ii) fails if the N 2000 shapes' escape does not rise (the escape would not be a barrier crossing)"),
            theory_rows=[{k: v for k, v in r.items() if k not in ("grid_coarse",)} for r in th]),
        part2=dict(
            question="the swap test at N 1000 at ten realizations per cell: the first-transition visible peak on (2000, 500) over (500, 2000) on the circuit and on the ordinary RBM (Part Q's 1.64 and 1.34 at four realizations), the hidden peaks and the layer split",
            rows="the off-diagonal driver's first-transition rows (tag ft) at seeds 4 to 9 on shapes a (500, 2000) and b (2000, 500), arms paper (circuit) and rbm_pcd (24 rows), with the landed schedules (pilots/schedule.json copied from results/e4_rkm_offdiag/), rates (rates.json copied), data (regenerated by the same generator; spectrum asserted equal to the landed report's) and the Bachtis estimator (peak_first / first_window, the under-resolved flag); the landed seeds 0 to 3 (the pilot and three ft rows per cell) are read from results/e4_rkm_offdiag/runs/ unchanged",
            readers="per cell the geometric mean and log standard error of the visible peak chi along u1, the hidden peak chih along v1, the connected chiabs, the layer split chih / chi and the geometric mean sqrt(chi chih); the ratio b / a with its standard error (the logs' standard errors in quadrature), Part Q's offdiag_ratio reader beside",
            predictions=dict(
                P2a="circuit visible ratio 1.64 within 0.05 (Part Q's 1.643 at 4 + 4); its standard error at 10 + 10: Part Q's per-realization log sd of 0.07 per shape gives 0.031 in the log (3.1 percent); the brief's 2 percent would need about 25 realizations per cell, so the clause is stated as 'the standard error under 3.5 percent'",
                P2b="RBM visible ratio 1.34 within 0.05 (Part Q's 1.344)",
                P2c="the hidden ratio chih(2000, 500) / chih(500, 2000): circuit 0.385 within 0.03 (Part Q's four: 15.2 / 39.5; the hidden peak follows N_h, the own-size law's other half), RBM 0.93 within 0.06 (21.4 / 23.0)",
                P2d="the layer split chih / chi at the peak: circuit 0.48 on (2000, 500) and 2.07 on (500, 2000) within 0.05 and 0.15 (the slaving identity's 1 / rho and rho with the slaving constant); RBM 0.83 and 1.20 within 0.05",
                P2e="the own-size law (Parts U, AA): on the circuit the visible peaks follow N_v and the hidden N_h in the SAME direction on the training protocol as the static law, with the training exponent alpha - beta = log(ratio) / log 4 = 0.36 +- 0.03 (Part Q) rather than the static 0.5 (the peak crossed at the training rate, Part R 4.2); the harmonic-mean law (RBM): the geometric mean sqrt(chi chih) equal on the two shapes within 15 percent (the static law reads equal; Part Q's training rows 23.5 against 21.0, 12 percent, the bulk factor r_h / r_v and the saturation of Part AA 4.2 explaining the residual)",
                what_overturns="a circuit ratio outside 1.54 to 1.74 at a 3 percent standard error moves Part Q's number; a ratio within 0.1 of 1 at ten realizations would restore Bachtis's variable (nothing in the record allows it); the RBM's ratio and the circuit's differing by less than 2 standard errors would remove the two-temperature machine's distinction from the one-temperature one on this test"),
            landed=dict(circuit=landed["ratio"]["paper"], rbm=landed["ratio"]["rbm_pcd"])),
        compute=dict(lanes="CPU only, two single-thread lanes on logical cores 0 and 3 (taskset -c; CUDA hidden), nothing on the GPU, nothing on any other core; a watcher (watch.sh, every 60 s) SIGSTOPs a lane whose core carries a foreign heavy process (the effort 2 readings pool) and SIGCONTs it when the core is free again, every hold logged in holds.log; the coordination file clln_edges_fss_prl_agent.json refreshed every 30 min by the watcher",
                     budget="about 6 hours of wall time on the two lanes (12 lane-hours at most): Part 1's g_1 1.2 and 1.5 rows (36, 3 to 5 min each at a machine load of 15 to 20: bench.json, pilot_probe_*.txt timings) first, then Part 2's seeds 4 to 8 (10 circuit rows at 25 to 50 min, 10 RBM rows at 3 to 10 min, from the landed costs under load), then Part 1's g_1 2.0 rows (18, probit first), then Part 2's seed 9 (4 rows), then the extras",
                     cut_order=["the extras (N 2000 shapes, t1200)", "Part 1's g_1 2.0 rows (the RBM's first, then the probit's)", "Part 2's seed 9 (the tenth realization)"],
                     order="one shared rows file (rows.txt) in that priority order, both lanes claiming rows by mkdir; the analysis after each part and at the end"),
        rules="every parameter of any machine trained here is trained only by the contrastive local rule in its published one-sided form (Part 2's rows: the Bachtis Run's PCD-1 update, unchanged); Part 1 trains nothing (planted matrices); nothing feature-engineered on inputs; the readers and clauses above declared before any row; amendments dated",
        amendments=[])
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json", d["declared_at"])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended", d["amendments"][-1]["at"])


def cmd_plan(a):
    """rows.txt in the declared priority order."""
    L = [f"p1 {m} {nv} {nh} {bh:g} {bv:g} {g1:.1f} {seed}" for (m, nv, nh, bh, bv, g1, seed) in part1_rows_in_order() if g1 < 2.0]
    for seed in P2_NEW_SEEDS[:-1]:
        for shape in P2_SHAPES:
            for arm in P2_ARMS:
                L.append(f"p2 {shape} {arm} {seed}")
    L += [f"p1 {m} {nv} {nh} {bh:g} {bv:g} {g1:.1f} {seed}" for (m, nv, nh, bh, bv, g1, seed) in part1_rows_in_order() if g1 >= 2.0 and m == "probit"]
    L += [f"p1 {m} {nv} {nh} {bh:g} {bv:g} {g1:.1f} {seed}" for (m, nv, nh, bh, bv, g1, seed) in part1_rows_in_order() if g1 >= 2.0 and m == "rbm"]
    for shape in P2_SHAPES:
        for arm in P2_ARMS:
            L.append(f"p2 {shape} {arm} {P2_NEW_SEEDS[-1]}")
    # the extras (cut-able, last): the sweep-count check and the N 2000 shapes on the probit machine at g_1 1.5, seed 0
    L.append(f"p1 probit 2000 500 {BETA:g} {BETA:g} 1.5 0 t1200 1200")
    L.append(f"p1 probit 4000 1000 {BETA:g} {BETA:g} 1.5 0")
    L.append(f"p1 probit 1000 4000 {BETA:g} {BETA:g} 1.5 0")
    (ROOT / "rows.txt").write_text("\n".join(L) + "\n"); print(len(L), "rows ->", ROOT / "rows.txt")


def cmd_coord(a):
    doc = dict(agent="clln_edges_fss_prl_agent",
               task="clln-edges E4 (task clln-e4-fss-prl): the cascade's second-mode threshold (static) and the swap test at N 1000 at ten realizations; CPU only, two single-thread lanes on logical cores 0 and 3, no GPU process",
               proc_pattern="e4_fss_prl.py", updated=utcnow(),
               using=dict(cpu_cores=int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
               granted_to_peer=dict(cpu_cores=32 - int(a.cpu), gpu_procs=8, note="cores 0 and 3 only (the effort 2 readings pool's cores, idle; a pool worker on either core holds the lane by SIGSTOP until it is gone); every other core and the card are the peers'"),
               requests_to_peer=[], marginal_utility="DONE, no processes" if int(a.cpu) == 0 else "low: rows are minutes each; two lanes suffice")
    jdump(doc, COORD); print(json.dumps(doc))


def cmd_status(a):
    n1 = len(list((ROOT / "part1").glob("*.json"))) if (ROOT / "part1").exists() else 0
    done2 = [d.name for d in (ROOT / "runs").glob("*_ft") if (d / "log.txt").exists() and "done" in open(d / "log.txt").read()] if (ROOT / "runs").exists() else []
    rows = [l.split() for l in open(ROOT / "rows.txt")] if (ROOT / "rows.txt").exists() else []
    claims = sorted(p.name for p in (ROOT / "claims").glob("*")) if (ROOT / "claims").exists() else []
    print(json.dumps(dict(part1_done=n1, part1_planned=sum(1 for r in rows if r[0] == "p1"), part2_done=len(done2), part2_planned=sum(1 for r in rows if r[0] == "p2"), claims=len(claims), at=utcnow())))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("theory"); sub.add_parser("declare"); sub.add_parser("plan"); sub.add_parser("analyze"); sub.add_parser("figures"); sub.add_parser("status"); sub.add_parser("bench")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("static"); s.add_argument("--rows", required=True); s.add_argument("--core", default="?"); s.add_argument("--sweeps", type=int, default=N_SWEEPS); s.add_argument("--burn", type=int, default=BURN); s.add_argument("--no-lin", action="store_true")
    s = sub.add_parser("run2"); s.add_argument("--shape", required=True, choices=list(P2_SHAPES)); s.add_argument("--arm", required=True, choices=list(P2_ARMS)); s.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("coord"); s.add_argument("--cpu", type=int, default=2)
    a = p.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    ROOT.mkdir(parents=True, exist_ok=True)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
