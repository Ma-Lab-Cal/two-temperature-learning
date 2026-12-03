"""Task clln-e4-rkm-description: the "new description" of the binarized Kirchhoff machine's stationary state at the sizes the other results use
(RESEARCH_PLAN.md 13.1, docs/E4_PHASE.md Part U's Part 2 continued). Three parts on the RKM thread's machinery (clln_edges/rkm_noneq.py chains and
machine family; the non-equilibrium driver's shared planted instances; the finite-size-scaling driver's exact phase states and first-order resolvent):

  Part 1  the nested Boltzmann families F1 (one temperature), F2 (per-node scales), F4a (F1 plus J_hh = c W^T W) and F4 (F2 plus the same J_hh) fitted by
          MOMENT MATCHING (persistent-chain stochastic approximation of the exponential family's likelihood gradient; the dressing sampled exactly through an
          auxiliary Gaussian layer) to the phase state pi_B of the two-temperature logistic machine and the probit circuit at sampled sizes N_v + N_h 200 and
          500, size ratios 1/4, 1/2, 2, 4, bare w_eff 0, 0.8, 1.0, 1.2, 1.5, two seeds; held-out moments on the other half of the chains.
  Part 2  the quasipotential of the mean-field reduced chain (derivation.md): its numbers against (i) the exact phase states of the enumerable instances and
          (ii) the sampled (m_v, m_h) histograms of Part 1; the Gaussian-level Kullback-Leibler distance to the nearest fitted machine beside the dressing.
  Part 3  the sum and difference of the layer magnetizations with the sqrt(rho) weights of the slaving identity, re-read from the stored series of the landed
          off-diagonal rows (results/e4_rkm_offdiag, results/e4_rkm_noneq) and checked on Part 1's chains.

Commands (results under results/e4_rkm_description/):
  declare | amend      declared.json before any row (the per-row predictions are computed and stored by `declare`)
  rows                 the row list in the cut order (rows.txt)
  run --row ID         one Part 1 row: the machine's samples, the fits, the held-out moments, the quasipotential check, the sum / difference moments
  exact                Part 2 (i): the exact first-order dressing on the enumerable instances against the mean-field quasipotential
  part3                Part 3: the stored series of the landed off-diagonal rows
  analyze | figures | coord | status
Compute: CPU only, one single-thread process per lane on logical cores 28 and 29 (taskset), no CUDA context (CUDA_VISIBLE_DEVICES="").
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_rkm_description"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_description_agent.json")
ROOTS = {"offdiag": results_dir("e4_rkm_offdiag"), "noneq": results_dir("e4_rkm_noneq")}
FSS_ROOT = results_dir("e4_fss_theory")

# Part 1 plan: the shapes (N_v, N_h) at N_v + N_h = 200 and 500 and size ratios x = N_v / N_h of 1/4, 4 (the landed off-diagonal ratios) and 1/2, 2
SHAPES = [(40, 160), (160, 40), (100, 400), (400, 100), (67, 133), (133, 67), (167, 333), (333, 167)]
PRIMARY_SHAPES = [(40, 160), (160, 40), (100, 400), (400, 100)]
WEFF = [0.0, 0.8, 1.0, 1.2, 1.5]
SEEDS = [0, 1]
MACHINES = ["rbm_2t", "circuit"]
CHAINS, SWEEPS, BURN = 128, 900, 300            # the brief's 128 chains x 900 sweeps after burn-in; chains 0..63 train the fits, 64..127 are held out
THIN = 3                                        # the fit iterations read every third sweep of the training chains
FIT_ITERS = {"F1": 300, "F2": 800, "F4a": 500, "F4": 800}
MODEL_CHAINS, MODEL_SWEEPS_PER_ITER, MODEL_EVAL_SWEEPS = 128, 6, 600
EXACT_SHAPES = [(16, 4), (12, 8), (10, 10)]          # n_h <= 10: the one-sweep hidden kernel T0 is (2^n_h)^2 (the fss perturb set)
EXACT_SEEDS = [0, 1]
EXACT_EPS = [0.02, 0.1, 0.4]
SIGMA0, BETA = 1e-3, 0.1
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(60)
_GH_W = _GH_W / _GH_W.sum()


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    raise TypeError(str(type(o)))


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(msg, name="log.txt"):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(ROOT / name, "a") as f:
        f.write(line + "\n")


def row_id(n_v, n_h, w, machine, seed):
    return f"{machine}_{n_v}x{n_h}_w{w:g}_s{seed}"


def parse_row(rid):
    machine, shape, w, s = rid.rsplit("_", 3)
    n_v, n_h = (int(t) for t in shape.split("x"))
    return machine, n_v, n_h, float(w[1:]), int(s[1:])


def rows_in_order():
    """The cut order of the brief: w_eff 1.5 is cut first, then the ratio 1/2 and 2 shapes; within a tier seed 0 of every shape before seed 1."""
    tiers = [[s for s in PRIMARY_SHAPES], [s for s in SHAPES if s not in PRIMARY_SHAPES]]
    out = []
    for w_set in ([w for w in WEFF if w != 1.5], [1.5]):
        for shapes in tiers:
            for seed in SEEDS:
                for (n_v, n_h) in shapes:
                    for w in w_set:
                        for m in MACHINES:
                            out.append(row_id(n_v, n_h, w, m, seed))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the instance and the machines (the non-equilibrium driver's shared w_eff construction, the chains of clln_edges/rkm_noneq.py)
# ---------------------------------------------------------------------------------------------------------------------
def set_shared_weff(n_v, n_h, w_target, seed, c_max=400.0):
    """experiments/e4_rkm_noneq.set_shared_weff, imported when the driver chain imports cleanly, else the same ten lines (provenance: e4_rkm_noneq.py)."""
    try:
        from experiments import e4_rkm_noneq as Qd
        return Qd.set_shared_weff(n_v, n_h, w_target, seed, c_max)
    except Exception:  # noqa: BLE001
        from clln_edges import rkm_noneq as Q

        def weff_of(c):
            W, _, _ = Q.planted_W(n_v, n_h, c, seed)
            u1, _ = Q.top_direction(W)
            fam = Q.machine_family(W, n_v, n_h)
            return Q.effective_coupling_rbm(fam["rbm"].W.numpy(), u1), W
        if w_target <= 0:
            w, W = weff_of(0.0); return 0.0, W, w
        lo, hi = 0.0, c_max; w_lo, _ = weff_of(lo)
        if w_target <= w_lo:
            raise ValueError(f"set_shared_weff: the target shared w_eff {w_target:.4f} is at or below the bulk edge {w_lo:.4f} of the realization (N_v {n_v}, N_h {n_h}, seed {seed}): "
                             f"a target there is a bulk direction, not a planted mode (w_target 0 is the random init); task clln-e4-rkm-selfconsistent Part 3")
        for _ in range(60):
            c = 0.5 * (lo + hi); w, W = weff_of(c)
            if w < w_target:
                lo = c
            else:
                hi = c
        c = 0.5 * (lo + hi); w, W = weff_of(c)
        return c, W, w


def instance(n_v, n_h, w, seed):
    from clln_edges import rkm_noneq as Q
    c, W, w_shared = set_shared_weff(n_v, n_h, w, seed)
    fam = Q.machine_family(W, n_v, n_h)
    U, S, Vt = np.linalg.svd(W.numpy(), full_matrices=False)
    weff = dict(circuit=Q.effective_coupling_circuit(fam["circuit"], U[:, 0]), rbm_t=Q.effective_coupling_probit(fam["rbm_t"], U[:, 0]),
                rbm_2t=Q.effective_coupling_rbm(fam["rbm_2t"].W.numpy(), U[:, 0], fam["rbm_2t"].beta_h, fam["rbm_2t"].beta_v),
                rbm=Q.effective_coupling_rbm(fam["rbm"].W.numpy(), U[:, 0]))
    return dict(c=c, W=W, weff_shared=w_shared, fam=fam, U=U, S=S, V=Vt.T, weff=weff)


def ref_coupling(ch):
    """The reference coupling of the fit families: W_ref = (L1 / 2) sqrt(g_h g_v) W (the geometric-mean linearized temperature absorbed; the finite-size
    scaling driver's convention), with the chain's two linearized inverse temperatures in those units t_h = sqrt(beta_lin_h / beta_lin_v), t_v = 1 / t_h."""
    gh = float(ch.gain_h().mean()); gv = float(ch.gain_v().mean()); L1 = float(ch.L1)
    bh, bv = 0.5 * L1 * gh, 0.5 * L1 * gv
    return (0.5 * L1 * math.sqrt(gh * gv)) * ch.W.numpy(), dict(beta_lin_h=bh, beta_lin_v=bv, t_h=math.sqrt(bh / bv), t_v=math.sqrt(bv / bh), L1=L1,
                                                               gain_h_cv=float(ch.gain_h().std() / ch.gain_h().mean()), gain_v_cv=float(ch.gain_v().std() / ch.gain_v().mean()))


def gauss_mean(f, D):
    return float(np.sum(_GH_W * f(D * _GH_X)))


def chain_svd(ch):
    """The chain's own W (its units differ between the machines: the logistic RBMs carry W_rbm = rbm_scale x W) decomposed once and cached on the chain."""
    if not hasattr(ch, "_svd"):
        U, S, Vt = np.linalg.svd(ch.W.numpy(), full_matrices=False)
        ch._svd = (U, S, Vt.T)
    return ch._svd


def bulk_factors(ch, S=None):
    """r_h, r_v: the layers' mean conditional spin variances under the bulk field (the planted mode removed): r = 1 - E_z m'(D z)^2 with m' the link's mean
    spin (tanh for the logistic, erf(. / sqrt 2) for the probit) and D^2 the bulk link-argument variance per node (gain^2 x the bulk Frobenius mass / N)."""
    W = ch.W.numpy(); n_v, n_h = W.shape
    S = chain_svd(ch)[1]
    bulk = float((W ** 2).sum() - S[0] ** 2)
    gh = float(ch.gain_h().mean()); gv = float(ch.gain_v().mean())
    Dh = gh * math.sqrt(max(bulk, 0.0) / n_h); Dv = gv * math.sqrt(max(bulk, 0.0) / n_v)
    if ch.link == "logistic":
        q = lambda D: gauss_mean(lambda u: np.tanh(u) ** 2, D)
    else:
        q = lambda D: gauss_mean(lambda u: (np.vectorize(math.erf)(u / math.sqrt(2))) ** 2, D)
    return dict(r_h=1 - q(Dh), r_v=1 - q(Dv), D_h=Dh, D_v=Dv)


# ---------------------------------------------------------------------------------------------------------------------
# the mean-field reduced chain (derivation.md): conditional-mean maps along the planted mode, the quasipotential, the Gaussian level
# ---------------------------------------------------------------------------------------------------------------------
def mode_maps(ch, u1, v1, S):
    """F_h(q_v) = E[v1 . h | q_v] and F_v(q_h) = E[u1 . v | q_h] along the top singular pair in unit-vector units (q = e . s), with the bulk averaged as a
    Gaussian field per node (D from bulk_factors); also the conditional variances R_h(q_v) = sum_j v1_j^2 (1 - m_j^2) and R_v(q_h). The planted field on hidden
    node j at visible amplitude q_v is gain_h,j s1 q_v v1_j (W = sum_k s_k u_k v_k^T); nodes are vectorized, z by Gauss-Hermite."""
    import torch
    W = ch.W.numpy(); s1 = float(chain_svd(ch)[1][0])
    gh = ch.gain_h().numpy(); gv = ch.gain_v().numpy()
    bf = bulk_factors(ch)
    if ch.link == "logistic":
        mfun = np.tanh
    else:
        from scipy.special import erf
        mfun = lambda a: erf(a / math.sqrt(2))
    def F_h(q):
        a = gh[None, :] * s1 * q * v1[None, :] + bf["D_h"] * _GH_X[:, None]        # (Z, N_h)
        m = (_GH_W[:, None] * mfun(a)).sum(0)
        m2 = (_GH_W[:, None] * mfun(a) ** 2).sum(0)
        return float(v1 @ m), float((v1 ** 2) @ (1 - m2))
    def F_v(q):
        a = gv[None, :] * s1 * q * u1[None, :] + bf["D_v"] * _GH_X[:, None]
        m = (_GH_W[:, None] * mfun(a)).sum(0)
        m2 = (_GH_W[:, None] * mfun(a) ** 2).sum(0)
        return float(u1 @ m), float((u1 ** 2) @ (1 - m2))
    return F_h, F_v, bf


def slopes(F, q0=0.0, dq=1e-3):
    return (F(q0 + dq)[0] - F(q0 - dq)[0]) / (2 * dq)


def reduced_chain(ch, u1, v1, S, n_grid=801, q_max=None):
    """The one-slow-mode reduced chain of the mean-field derivation (derivation.md section 3): the visible amplitude's composed map q_v -> F_v(F_h(q_v) +
    xi_h) + xi_v with the conditional noise variances R_h, R_v, as a Markov chain on a grid of q_v, its exact stationary density by power iteration (the
    finite-N quasipotential), and the joint (q_v, q_h) law of pi_B (q_h first, then q_v | q_h). Returns the predicted moments: chi_v, chi_h, cov, corr, the
    means of |q|, the ordered amplitude (the deterministic fixed point) and the local Gaussian-level numbers."""
    n_v, n_h = ch.W.shape
    F_h, F_v, bf = mode_maps(ch, u1, v1, S)
    K_h, K_v = slopes(F_h), slopes(F_v)
    g = K_h * K_v
    # the deterministic fixed point of the composed map (the ordered amplitude), from a start at 2 sqrt(N) in q units
    q = 0.5 * math.sqrt(n_v)
    for _ in range(2000):
        qn = F_v(F_h(q)[0])[0]
        if abs(qn - q) < 1e-10:
            break
        q = qn
    q_star = q if q > 1e-3 else 0.0
    qh_star = F_h(q_star)[0]
    # the grid chain
    if q_max is None:
        q_max = max(3.0 * math.sqrt(n_v) * 0.6, abs(q_star) * 1.6 + 6.0)
        q_max = min(q_max, math.sqrt(n_v) * 1.0)
    grid = np.linspace(-q_max, q_max, n_grid); dq = grid[1] - grid[0]
    Fh = np.array([F_h(x) for x in grid]); Fv_of_h = None
    # q_h | q_v is Gaussian with mean Fh[:, 0] and variance Fh[:, 1]; q_v' | q_h Gaussian with mean F_v(q_h), variance R_v(q_h): compose on the grid of q_h
    gh_grid = np.linspace(-q_max * 1.2, q_max * 1.2, n_grid)
    Fv = np.array([F_v(x) for x in gh_grid])
    def gauss(x, mu, var):
        return np.exp(-(x - mu) ** 2 / (2 * var)) / np.sqrt(2 * math.pi * var)
    # T_hv[i, k] = P(q_h = gh_grid[k] | q_v = grid[i]) dq_h ; T_vh[k, j] = P(q_v' = grid[j] | q_h = gh_grid[k]) dq
    dqh = gh_grid[1] - gh_grid[0]
    T_hv = gauss(gh_grid[None, :], Fh[:, 0][:, None], Fh[:, 1][:, None]) * dqh
    T_hv /= T_hv.sum(1, keepdims=True)
    T_vh = gauss(grid[None, :], Fv[:, 0][:, None], Fv[:, 1][:, None]) * dq
    T_vh /= T_vh.sum(1, keepdims=True)
    T = T_hv @ T_vh
    p = np.ones(n_grid) / n_grid
    for _ in range(5000):
        pn = p @ T
        if np.abs(pn - p).max() < 1e-13:
            p = pn; break
        p = pn
    p_v = p / p.sum()                                   # the stationary law of q_v (both phases share it)
    p_h = (p_v @ T_hv); p_h /= p_h.sum()                # the stationary law of q_h
    # pi_B pairing: q_h ~ p_h, q_v' | q_h ~ T_vh
    joint_B = p_h[:, None] * T_vh                       # (k over q_h, j over q_v)
    Ev = float(p_v @ grid); Ev2 = float(p_v @ grid ** 2); Eabs_v = float(p_v @ np.abs(grid))
    Eh = float(p_h @ gh_grid); Eh2 = float(p_h @ gh_grid ** 2); Eabs_h = float(p_h @ np.abs(gh_grid))
    Evh = float(np.sum(joint_B * gh_grid[:, None] * grid[None, :]))
    chi_v = Ev2 - Ev ** 2; chi_h = Eh2 - Eh ** 2; cov = Evh - Ev * Eh
    # the within-well (connected) numbers: fold by the sign of q_v (the thread's chiabs = <q^2> - <|q|>^2 for each layer; the cross term folded by sign(q_v))
    chiabs_v = Ev2 - Eabs_v ** 2; chiabs_h = Eh2 - Eabs_h ** 2
    sgn = np.sign(grid)[None, :]
    Evh_fold = float(np.sum(joint_B * sgn * gh_grid[:, None] * np.abs(grid)[None, :]))
    cov_fold = Evh_fold - Eabs_v * float(np.sum(joint_B * sgn * gh_grid[:, None]))
    # the Gaussian level at the paramagnetic fixed point: the linear two-temperature chain's stationary covariance (derivation.md eq. 11)
    Rh0 = F_h(0.0)[1]; Rv0 = F_v(0.0)[1]
    lin = dict(K_h=K_h, K_v=K_v, g=g, R_h0=Rh0, R_v0=Rv0)
    if g < 1:
        chi_v_lin = (K_v ** 2 * Rh0 + Rv0) / (1 - g ** 2); chi_h_lin = (K_h ** 2 * Rv0 + Rh0) / (1 - g ** 2)
        lin.update(chi_v=chi_v_lin, chi_h=chi_h_lin, cov_B=K_v * chi_h_lin, cov_A=K_h * chi_v_lin)
    # the quadratic quasipotential coefficients (the local Gaussian well at the ordered fixed point) from the local slopes
    if q_star > 0:
        Kh_loc = slopes(F_h, q_star); Kv_loc = slopes(F_v, qh_star); g_loc = Kh_loc * Kv_loc
        Rh_loc = F_h(q_star)[1]; Rv_loc = F_v(qh_star)[1]
        lin.update(q_star=q_star, qh_star=qh_star, m_star_v=q_star / math.sqrt(n_v), m_star_h=qh_star / math.sqrt(n_h), K_h_loc=Kh_loc, K_v_loc=Kv_loc, g_loc=g_loc)
        if g_loc < 1:
            lin.update(chiabs_v_loc=(Kv_loc ** 2 * Rh_loc + Rv_loc) / (1 - g_loc ** 2), chiabs_h_loc=(Kh_loc ** 2 * Rv_loc + Rh_loc) / (1 - g_loc ** 2))
    return dict(chi_v=chi_v, chi_h=chi_h, cov_B=cov, corr_B=cov / math.sqrt(chi_v * chi_h), mabs_v=Eabs_v, mabs_h=Eabs_h, chiabs_v=chiabs_v, chiabs_h=chiabs_h,
                cov_fold_B=cov_fold, q_star=q_star, qh_star=qh_star, width_ratio=math.sqrt(chi_h / chi_v), lin=lin, bulk=bf,
                grid_v=grid, p_v=p_v, grid_h=gh_grid, p_h=p_h)


def c_first_order(beta_h, beta_v, g):
    """The predicted scale of the intra-hidden dressing J_hh = c W_ref^T W_ref of pi_B (derivation.md eq. 11 to 13): c_A = (beta_h - beta_v) / (beta_h (1 + g)),
    g the round-trip gain along the planted mode; the quadratic observable's resolvent under one sweep is (1 - g) / (1 - g^2) = 1 / (1 + g), finite and smooth
    through the onset g = 1, and the sign is that of beta_h - beta_v (zero at equal temperatures)."""
    return (beta_h - beta_v) / (beta_h * (1.0 + g))


def c_linear_mode(beta_h, beta_v, g):
    """The brief's alternative c_C = (beta_h - beta_v) / (beta_h (1 - g)), the linear mode's resolvent (Part U's phrase), declared to be refuted: it diverges at
    the onset and changes sign beyond it; nan at g = 1."""
    return (beta_h - beta_v) / (beta_h * (1.0 - g)) if abs(1.0 - g) > 1e-6 else float("nan")


def dressing_predictions(ch, u1, v1, S, ref):
    """The declared predictions of the dressing scale c (J_hh = c W_ref^T W_ref in the fitted energy) and the F4 temperature (derivation.md section 4):
      A  first order in the temperature difference: c_A = (beta_h - beta_v) / (beta_h (1 + g)), g = w_eff^2 the bare round-trip gain of the machine along u1
      C  the brief's phrase (the linear-mode resolvent): c_C = (beta_h - beta_v) / (beta_h (1 - g))
      B  the Gaussian level at finite temperature difference on the planted mode: c_B = (1 / (2 s_ref^2)) [1 / chi_h^(bv) - 1 / chi_h], chi_h the chain's
         stationary variance of q_h, chi_h^(bv) that of the equilibrium machine at the last-updated layer's temperature on both layers
      t_v the F4 inter-layer temperature in W_ref units: sqrt(beta_lin_v / beta_lin_h) (pi_B keeps the visible conditional exactly)."""
    import torch
    from clln_edges import rkm_noneq as Q
    n_v, n_h = ch.W.shape
    bh, bv = ref["beta_lin_h"], ref["beta_lin_v"]
    Wn = ch.W.numpy()
    wq = Q.effective_coupling_rbm(Wn, u1, bh, bv) if ch.link == "logistic" else (Q.effective_coupling_circuit(ch, u1) if hasattr(ch, "M_h") else Q.effective_coupling_probit(ch, u1))
    g = wq ** 2
    out = dict(weff_machine=wq, g=g, c_A=c_first_order(bh, bv, g), c_C=c_linear_mode(bh, bv, g), t_v=ref["t_v"], t_h=ref["t_h"])
    # B: the planted mode's Gaussian level with the bulk factors; slopes from the conditional-mean maps
    F_h, F_v, bf = mode_maps(ch, u1, v1, S)
    K_h, K_v = slopes(F_h), slopes(F_v); Rh0 = F_h(0.0)[1]; Rv0 = F_v(0.0)[1]; gg = K_h * K_v
    s_ref2 = float(bh * bv * chain_svd(ch)[1][0] ** 2)                       # s_ref = (L1/2) sqrt(g_h g_v) s1 = sqrt(beta_lin_h beta_lin_v) s1, s1 of the chain's own W
    out.update(K_h=K_h, K_v=K_v, g_bulk=gg, r_h=bf["r_h"], r_v=bf["r_v"], s_ref2=s_ref2)
    if gg < 1:
        chi_h = (K_h ** 2 * Rv0 + Rh0) / (1 - gg ** 2)
        # the equilibrium machine at beta_v on both layers: hidden slope K_h (bv) = K_h beta_v / beta_h (annealed), round trip K_v^2 beta_v / beta_h
        Kh_bv = K_h * bv / bh; g_bv = Kh_bv * K_v
        if g_bv < 1:
            chi_h_bv = (Kh_bv ** 2 * Rv0 + Rh0) / (1 - g_bv ** 2)
            out.update(chi_h_lin=chi_h, chi_h_bv=chi_h_bv, c_B=0.5 * (1 / chi_h_bv - 1 / chi_h) / s_ref2)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# sampling the machine and the fitted families
# ---------------------------------------------------------------------------------------------------------------------
def sample_machine(ch, n_chains, n_sweeps, burn, seed):
    """pi_B samples: the state after each visible half step (h drawn from the previous v, v from that h), from random visible states; int8 (T, B, N)."""
    import torch
    gen = torch.Generator().manual_seed(90001 + seed)
    n_v, n_h = ch.W.shape
    v = torch.where(torch.rand((n_chains, n_v), generator=gen) < 0.5, 1.0, -1.0).double()
    V = torch.empty((n_sweeps, n_chains, n_v), dtype=torch.int8); H = torch.empty((n_sweeps, n_chains, n_h), dtype=torch.int8)
    for t in range(burn + n_sweeps):
        h = ch.sample_h(v, gen); v = ch.sample_v(h, gen)
        if t >= burn:
            V[t - burn] = v.to(torch.int8); H[t - burn] = h.to(torch.int8)
    return V, H


class FitSampler:
    """Block Gibbs for p(v, h) proportional to exp(v^T W' h + c h^T G h), G = W_ref^T W_ref, with the intra-hidden term sampled exactly through an auxiliary
    Gaussian layer: for c > 0, exp(c |W_ref h|^2) = E_z exp(sqrt(2c) z . W_ref h), z ~ N(0, I_Nv); for c < 0 the diagonal shift mu I (a constant on +-1 spins)
    makes |c| (mu I - G) = |c| B^T B positive, B = sqrtm(mu I - G), and z ~ N(0, I_Nh). Conditionals: h | v, z factorized (field (v W')_j + sqrt(2|c|) (z A)_j
    with A = W_ref or B), v | h factorized, z | h Gaussian. P(s = +1 | field) = sigmoid(2 field) (the thread's +-1 convention)."""

    def __init__(self, W_ref, n_chains, gen):
        import torch
        self.Wr = torch.tensor(W_ref, dtype=torch.float64)
        self.n_v, self.n_h = self.Wr.shape
        G = self.Wr.T @ self.Wr
        lam, Vec = torch.linalg.eigh(G)
        mu = float(lam.max()) * (1 + 1e-9)
        self.B = (Vec * torch.sqrt((mu - lam).clamp_min(0.0))[None, :]) @ Vec.T
        self.gen = gen; self.n_chains = n_chains
        self.v = torch.where(torch.rand((n_chains, self.n_v), generator=gen) < 0.5, 1.0, -1.0).double()
        self.h = torch.where(torch.rand((n_chains, self.n_h), generator=gen) < 0.5, 1.0, -1.0).double()
        self.z = None

    def sweeps(self, Wp, c, n, accumulate=False):
        """n block-Gibbs sweeps; with accumulate the running moments over the n states after each sweep: M = <v h^T>, t4h = <|W_ref h|^2>, e = <v W' h>."""
        import torch
        v, h = self.v, self.h
        a2 = math.sqrt(2 * abs(c)) if c != 0 else 0.0
        A = self.Wr if c > 0 else self.B
        M = torch.zeros_like(self.Wr) if accumulate else None; t4 = 0.0
        for _ in range(n):
            field_h = v @ Wp
            if c != 0:
                mean_z = a2 * (h @ A.T if c > 0 else h @ A)                    # (B, N_v) for c > 0, (B, N_h) for c < 0
                z = mean_z + torch.randn(mean_z.shape, generator=self.gen, dtype=torch.float64)
                field_h = field_h + a2 * (z @ A)                               # (B, N_h) in both cases (A symmetric for c < 0)
            u = torch.rand(field_h.shape, generator=self.gen, dtype=torch.float64)
            h = torch.where(u < torch.sigmoid(2.0 * field_h), 1.0, -1.0).double()
            field_v = h @ Wp.T
            u = torch.rand(field_v.shape, generator=self.gen, dtype=torch.float64)
            v = torch.where(u < torch.sigmoid(2.0 * field_v), 1.0, -1.0).double()
            if accumulate:
                M += v.T @ h / (v.shape[0] * n); t4 += float(((h @ self.Wr.T) ** 2).sum(1).mean()) / n
        self.v, self.h = v, h
        if accumulate:
            return v, h, dict(M=M, t4=t4)
        return v, h


def coupling_of(family, theta, Wr):
    import torch
    if family in ("F1", "F4a"):
        return math.exp(theta["log_beta"]) * Wr
    return torch.exp(theta["l_v"])[:, None] * Wr * torch.exp(theta["l_h"])[None, :]


def data_summary(Wr, V, H):
    """The theta-independent data moments the families need: M = <v h^T> (N_v, N_h) and t4 = <|W_ref h|^2>."""
    import torch
    return dict(M=V.T @ H / V.shape[0], t4=float(((H @ Wr.T) ** 2).sum(1).mean()))


def stats_grad(family, theta, Wr, summ):
    """E[dE / dtheta] from the moment summary (M, t4): E = v^T W' h + c h^T G h with W' = D_v W_ref D_h (or beta' W_ref); dE / d l_vi = d_vi sum_j W_ref,ij d_hj M_ij,
    dE / d l_hj likewise, dE / d log beta' = beta' sum_ij W_ref,ij M_ij, dE / dc = t4."""
    import torch
    M = summ["M"]; out = {}
    if family in ("F1", "F4a"):
        out["log_beta"] = math.exp(float(theta["log_beta"])) * float((Wr * M).sum())
    else:
        dv = torch.exp(theta["l_v"]); dh = torch.exp(theta["l_h"]); WM = Wr * M
        out["l_v"] = dv * (WM @ dh); out["l_h"] = dh * (dv @ WM)
    if family in ("F4a", "F4"):
        out["c"] = summ["t4"]
    return out


def fit_family(family, Wr, summ_data, init=None, iters=300, seed=0, lr=0.05):
    """Moment matching by persistent-chain stochastic approximation of the likelihood gradient (E_data - E_model of the family's sufficient statistics),
    Adam steps on the log scales and c, Polyak averaging over the last quarter; the fields fixed at zero by the planted instance's spin-flip symmetry."""
    import torch
    n_v, n_h = Wr.shape
    theta = {}
    if family in ("F1", "F4a"):
        theta["log_beta"] = torch.tensor(0.0 if init is None else init.get("log_beta", 0.0), dtype=torch.float64)
    else:
        theta["l_v"] = torch.zeros(n_v, dtype=torch.float64) if init is None or "l_v" not in init else torch.tensor(init["l_v"], dtype=torch.float64)
        theta["l_h"] = torch.zeros(n_h, dtype=torch.float64) if init is None or "l_h" not in init else torch.tensor(init["l_h"], dtype=torch.float64)
        if init is not None and "log_beta" in init and "l_v" not in init:
            theta["l_v"] += init["log_beta"] / 2; theta["l_h"] += init["log_beta"] / 2
    if family in ("F4a", "F4"):
        theta["c"] = torch.tensor(0.0 if init is None else init.get("c", 0.0), dtype=torch.float64)
    gen = torch.Generator().manual_seed(4242 + seed)
    sampler = FitSampler(Wr.numpy(), MODEL_CHAINS, gen)
    sampler.sweeps(coupling_of(family, theta, Wr), float(theta.get("c", 0.0)), 30)
    m1 = {k: torch.zeros_like(v) for k, v in theta.items()}; m2 = {k: torch.zeros_like(v) for k, v in theta.items()}
    avg = {k: torch.zeros_like(v) for k, v in theta.items()}; n_avg = 0
    b1, b2, eps = 0.9, 0.999, 1e-12
    hist = []
    for t in range(1, iters + 1):
        Wp = coupling_of(family, theta, Wr); c = float(theta.get("c", 0.0))
        vm, hm, summ_model = sampler.sweeps(Wp, c, MODEL_SWEEPS_PER_ITER, accumulate=True)
        gd = stats_grad(family, theta, Wr, summ_data); gm = stats_grad(family, theta, Wr, summ_model)
        lr_t = lr * min(1.0, 3.0 / math.sqrt(t))
        for k in theta:
            g = gd[k] - gm[k]
            if k == "c":
                g = g / (n_h * float((Wr ** 2).mean()) * n_v)           # scale the dressing statistic to order one per spin (Adam normalizes anyway)
            if k == "log_beta":
                g = g / (n_v * float(Wr.abs().mean()))
            g = torch.as_tensor(g, dtype=torch.float64)
            m1[k] = b1 * m1[k] + (1 - b1) * g; m2[k] = b2 * m2[k] + (1 - b2) * g * g
            mh = m1[k] / (1 - b1 ** t); vh = m2[k] / (1 - b2 ** t)
            theta[k] = theta[k] + lr_t * mh / (torch.sqrt(vh) + eps)
        if family in ("F2", "F4"):                                           # the gauge: a common factor between the two scale vectors is unidentified
            shift = 0.5 * (theta["l_v"].mean() - theta["l_h"].mean()); theta["l_v"] -= shift; theta["l_h"] += shift
        if t > 3 * iters // 4:
            for k in theta:
                avg[k] += theta[k]
            n_avg += 1
        if t % 50 == 0 or t == iters:
            hist.append(dict(t=t, **{k: float(v) for k, v in theta.items() if v.dim() == 0}, l_v_mean=float(theta["l_v"].mean()) if "l_v" in theta else None))
    theta = {k: v / n_avg for k, v in avg.items()}
    # the final model sample (the moments against the training half and the held-out half)
    Wp = coupling_of(family, theta, Wr); c = float(theta.get("c", 0.0))
    sampler.sweeps(Wp, c, 50)
    vs, hs = [], []
    for _ in range(MODEL_EVAL_SWEEPS // THIN):
        vm, hm = sampler.sweeps(Wp, c, THIN); vs.append(vm.to(torch.int8)); hs.append(hm.to(torch.int8))
    Vm = torch.stack(vs); Hm = torch.stack(hs)                                 # (T, B, N)
    out = dict(family=family, theta={k: (float(v) if v.dim() == 0 else v.numpy().tolist()) for k, v in theta.items()}, hist=hist)
    if "log_beta" in theta:
        out["beta_prime"] = math.exp(float(theta["log_beta"]))
    if "l_v" in theta:
        out["d_v_mean"] = float(torch.exp(theta["l_v"]).mean()); out["d_h_mean"] = float(torch.exp(theta["l_h"]).mean())
        out["d_v_cv"] = float(torch.exp(theta["l_v"]).std() / torch.exp(theta["l_v"]).mean()); out["d_h_cv"] = float(torch.exp(theta["l_h"]).std() / torch.exp(theta["l_h"]).mean())
        out["beta_prime_geo"] = math.exp(0.5 * float(theta["l_v"].mean() + theta["l_h"].mean()))
    if "c" in theta:
        out["c"] = float(theta["c"])
    return out, Vm, Hm, theta


def moment_set(V, H, Wr, U, Vt, k_modes=4):
    """The held-out moment set on a sample (T, B, N) int8: per-chain means of the scalar statistics (energy, the two intra-layer forms, the per-mode second
    moments, cross moments, |q|) and the per-node energies; returns the pooled means, the standard errors over the chains, and the top-k mode covariance
    (raw and sign-folded by q_v1)."""
    import torch
    T, B, n_v = V.shape; n_h = H.shape[2]
    Vf = V.double().reshape(-1, n_v); Hf = H.double().reshape(-1, n_h)
    Uk = torch.tensor(U[:, :k_modes], dtype=torch.float64); Vk = torch.tensor(Vt[:, :k_modes], dtype=torch.float64)
    qv = Vf @ Uk; qh = Hf @ Vk                                                 # (S, k)
    e = ((Vf @ Wr) * Hf).sum(1); t4h = ((Hf @ Wr.T) ** 2).sum(1); t4v = ((Vf @ Wr) ** 2).sum(1)
    per_chain = lambda x: x.reshape(T, B, -1).mean(0)                          # (B, k)
    cols = {"energy": e[:, None], "T4h": t4h[:, None], "T4v": t4v[:, None], "qv2": qv ** 2, "qh2": qh ** 2, "qvqh": qv * qh, "absqv": qv.abs(), "absqh": qh.abs(),
            "qv": qv, "qh": qh}
    out = {}
    for name, x in cols.items():
        pc = per_chain(x)
        out[name] = pc.mean(0).numpy().tolist(); out[name + "_se"] = (pc.std(0, unbiased=True) / math.sqrt(B)).numpy().tolist()
    # per-node energies (the F2 statistics): their chain means as vectors
    ev = per_chain(Vf * (Hf @ Wr.T)); eh = per_chain((Vf @ Wr) * Hf)
    out["node_e_v"] = ev.mean(0).numpy().tolist(); out["node_e_h"] = eh.mean(0).numpy().tolist()
    out["node_e_v_se"] = (ev.std(0, unbiased=True) / math.sqrt(B)).numpy().tolist(); out["node_e_h_se"] = (eh.std(0, unbiased=True) / math.sqrt(B)).numpy().tolist()
    Q = torch.cat([qv, qh], 1).numpy()
    out["cov_modes"] = np.cov(Q.T).tolist()
    sgn = np.sign(Q[:, 0:1]); Qf = Q * sgn
    out["mean_fold"] = Qf.mean(0).tolist(); out["cov_fold"] = np.cov(Qf.T).tolist()
    out["n_samples"] = int(Vf.shape[0]); out["k_modes"] = k_modes
    return out


def compare_moments(md, mm):
    """z-scores of the model's moments against the held-out data's (the data's standard error; the model's added in quadrature when it is there) on the
    scalar set, the mean |z| and the RMS relative mismatch of the per-node energies."""
    out = {}; zs = []
    for name in ("energy", "T4h", "T4v"):
        se = math.sqrt(md[name + "_se"][0] ** 2 + mm.get(name + "_se", [0])[0] ** 2)
        z = (mm[name][0] - md[name][0]) / se if se > 0 else float("nan"); out["z_" + name] = z; zs.append(abs(z))
    for name in ("qv2", "qh2", "qvqh", "absqv", "absqh"):
        se = math.sqrt(md[name + "_se"][0] ** 2 + mm.get(name + "_se", [0])[0] ** 2)
        z = (mm[name][0] - md[name][0]) / se if se > 0 else float("nan"); out["z_" + name + "_1"] = z; zs.append(abs(z))
        out["rel_" + name + "_1"] = (mm[name][0] - md[name][0]) / md[name][0] if md[name][0] != 0 else float("nan")
    out["mean_abs_z"] = float(np.mean(zs))
    dv = np.array(mm["node_e_v"]) - np.array(md["node_e_v"]); dh = np.array(mm["node_e_h"]) - np.array(md["node_e_h"])
    sv = np.sqrt(np.array(md["node_e_v_se"]) ** 2 + np.array(mm.get("node_e_v_se", md["node_e_v_se"])) ** 2); sh = np.sqrt(np.array(md["node_e_h_se"]) ** 2 + np.array(mm.get("node_e_h_se", md["node_e_h_se"])) ** 2)
    out["node_rms_z_v"] = float(np.sqrt(np.mean((dv / sv) ** 2))); out["node_rms_z_h"] = float(np.sqrt(np.mean((dh / sh) ** 2)))
    out["node_rms_rel_v"] = float(np.sqrt(np.mean(dv ** 2)) / np.sqrt(np.mean(np.array(md["node_e_v"]) ** 2))); out["node_rms_rel_h"] = float(np.sqrt(np.mean(dh ** 2)) / np.sqrt(np.mean(np.array(md["node_e_h"]) ** 2)))
    out["all_mean_abs_z"] = float(np.mean(zs + [out["node_rms_z_v"], out["node_rms_z_h"]]))
    # the Gaussian-level KL per site between the data's and the model's mode covariances (the dressing's residual in the top modes), raw and folded
    for key in ("cov_modes", "cov_fold"):
        S = np.array(md[key]); Sf = np.array(mm[key]); k = S.shape[0]
        try:
            kl = 0.5 * (np.trace(np.linalg.solve(Sf, S)) - k + math.log(np.linalg.det(Sf) / np.linalg.det(S)))
            out["kl_gauss_" + key] = float(kl)
            S1 = S[np.ix_([0, k // 2], [0, k // 2])]; Sf1 = Sf[np.ix_([0, k // 2], [0, k // 2])]
            out["kl_gauss_mode1_" + key] = float(0.5 * (np.trace(np.linalg.solve(Sf1, S1)) - 2 + math.log(np.linalg.det(Sf1) / np.linalg.det(S1))))
        except Exception:  # noqa: BLE001
            out["kl_gauss_" + key] = float("nan")
    return out


def sum_difference(md, n_v, n_h, rho_q):
    """Part 3 on a sampled covariance: the variances (N_v-normalized, per-spin units m = q / sqrt(N)) of m_v +- m_h / sqrt(rho) with the sqrt(rho) weight of the
    slaving identity (rho the per-spin gain ratio K_h / K_v, so that in unit-vector units the weight on q_h is sqrt(rho_q) = sqrt(rho / x)... passed as rho_q
    = K_h^q / K_v^q, the unit-vector gain ratio) and of the unweighted m_v +- m_h; the exact slaved residual q_v - K_v q_h (pi_B) beside them."""
    S = np.array(md["cov_modes"]); k = S.shape[0] // 2
    chi_v, chi_h, C = S[0, 0], S[k, k], S[0, k]
    x = n_v / n_h
    # per-spin m = q / sqrt(N); the per-spin gain ratio rho = rho_q x, so m_v +- m_h / sqrt(rho) = (q_v +- q_h / sqrt(rho_q)) / sqrt(N_v) and N_v var = var(q_v +- wq q_h)
    wq = 1.0 / math.sqrt(rho_q) if rho_q > 0 else 1.0
    out = dict(chi_v=float(chi_v), chi_h=float(chi_h), cov=float(C), corr=float(C / math.sqrt(chi_v * chi_h)),
               V_plus=float(chi_v + wq ** 2 * chi_h + 2 * wq * C), V_minus=float(chi_v + wq ** 2 * chi_h - 2 * wq * C),
               V_sum=float(chi_v + x * chi_h + 2 * math.sqrt(x) * C), V_diff=float(chi_v + x * chi_h - 2 * math.sqrt(x) * C), weight_q=wq)
    K_v = C / chi_h if chi_h > 0 else float("nan")
    out["K_v_regress"] = float(K_v); out["V_resid_B"] = float(chi_v - C ** 2 / chi_h) if chi_h > 0 else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# a Part 1 row
# ---------------------------------------------------------------------------------------------------------------------
def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    from clln_edges import rkm_noneq as Q
    out_dir = ROOT / "rows"; out_dir.mkdir(parents=True, exist_ok=True)
    for rid in a.row:
        path = out_dir / f"{rid}.json"
        if path.exists() and not a.fresh:
            print("exists", rid); continue
        claim = out_dir / f"{rid}.claim"
        try:
            fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        except FileExistsError:
            print("claimed", rid); continue
        t0 = time.time()
        machine, n_v, n_h, w, seed = parse_row(rid)
        inst = instance(n_v, n_h, w, seed); ch = inst["fam"][machine]
        Wr_np, ref = ref_coupling(ch); Wr = torch.tensor(Wr_np, dtype=torch.float64)
        u1, v1 = inst["U"][:, 0], inst["V"][:, 0]
        rec = dict(id=rid, machine=machine, n_v=n_v, n_h=n_h, w_target=w, seed=seed, c_planted=inst["c"], weff_shared=inst["weff_shared"], weff=inst["weff"], sv=inst["S"][:4].tolist(),
                   ref=ref, generated=utcnow())
        rec["prediction"] = dressing_predictions(ch, u1, v1, inst["S"], ref)
        # the samples of pi_B
        V, H = sample_machine(ch, CHAINS, SWEEPS, BURN, seed)
        t_s = time.time() - t0
        Vtr, Htr = V[::THIN, :CHAINS // 2].double().reshape(-1, n_v), H[::THIN, :CHAINS // 2].double().reshape(-1, n_h)
        summ = data_summary(Wr, Vtr, Htr); del Vtr, Htr
        md_test = moment_set(V[:, CHAINS // 2:], H[:, CHAINS // 2:], Wr, inst["U"], inst["V"])
        md_train = moment_set(V[:, :CHAINS // 2], H[:, :CHAINS // 2], Wr, inst["U"], inst["V"])
        rec["data_test"] = md_test; rec["data_train"] = {k: v for k, v in md_train.items() if not k.startswith("node")}
        rec["sampling_seconds"] = t_s
        # the sum / difference reading on the machine's own samples and on the equilibrium control (the one-temperature RBM on the same W) : Part 3 (b)
        pred = rec["prediction"]; rho_q = pred["K_h"] / pred["K_v"] if pred["K_v"] != 0 else float("nan")
        rec["sumdiff"] = sum_difference(md_test, n_v, n_h, rho_q); rec["sumdiff"]["rho_q"] = rho_q
        if machine == "rbm_2t" or a.control:
            ch_eq = inst["fam"]["rbm"]
            Ve, He = sample_machine(ch_eq, CHAINS // 2, SWEEPS, BURN, seed + 7)
            md_eq = moment_set(Ve, He, torch.tensor(ref_coupling(ch_eq)[0], dtype=torch.float64), inst["U"], inst["V"])
            pe = dressing_predictions(ch_eq, u1, v1, inst["S"], ref_coupling(ch_eq)[1])
            rec["control_rbm"] = dict(moments={k: v for k, v in md_eq.items() if not k.startswith("node")}, prediction=pe,
                                      sumdiff=sum_difference(md_eq, n_v, n_h, pe["K_h"] / pe["K_v"]), sumdiff_at_2t_weights=sum_difference(md_eq, n_v, n_h, rho_q))
        # the fits
        fits = {}; init = None; t1 = time.time()
        f1, Vm, Hm, th1 = fit_family("F1", Wr, summ, None, FIT_ITERS["F1"], seed)
        mm = moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f1["held_out"] = compare_moments(md_test, mm); f1["train"] = compare_moments(md_train, mm)
        f1["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F1"] = f1
        f4a, Vm, Hm, th4a = fit_family("F4a", Wr, summ, dict(log_beta=float(th1["log_beta"]), c=pred.get("c_A", 0.0)), FIT_ITERS["F4a"], seed)
        mm = moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f4a["held_out"] = compare_moments(md_test, mm); f4a["train"] = compare_moments(md_train, mm)
        f4a["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F4a"] = f4a
        f2, Vm, Hm, th2 = fit_family("F2", Wr, summ, dict(log_beta=float(th1["log_beta"])), FIT_ITERS["F2"], seed)
        mm = moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f2["held_out"] = compare_moments(md_test, mm); f2["train"] = compare_moments(md_train, mm)
        f2["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F2"] = f2
        f4, Vm, Hm, th4 = fit_family("F4", Wr, summ, dict(l_v=th2["l_v"].numpy().tolist(), l_h=th2["l_h"].numpy().tolist(), c=float(th4a["c"])), FIT_ITERS["F4"], seed)
        mm = moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f4["held_out"] = compare_moments(md_test, mm); f4["train"] = compare_moments(md_train, mm)
        f4["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F4"] = f4
        for f in fits.values():
            f["theta"] = {k: v for k, v in f["theta"].items() if k not in ("l_v", "l_h")}
        rec["fits"] = fits; rec["fit_seconds"] = time.time() - t1
        # Part 2 (ii): the mean-field reduced chain's quasipotential numbers against the sampled histograms
        t2 = time.time()
        rc = reduced_chain(ch, u1, v1, inst["S"])
        S = np.array(md_test["cov_modes"]); k = S.shape[0] // 2
        rec["quasipotential"] = {kk: vv for kk, vv in rc.items() if not kk.startswith("grid") and not kk.startswith("p_")}
        rec["quasipotential"]["sampled"] = dict(chi_v=float(S[0, 0]), chi_h=float(S[k, k]), cov_B=float(S[0, k]), corr_B=float(S[0, k] / math.sqrt(S[0, 0] * S[k, k])),
                                                mabs_v=md_test["absqv"][0], mabs_h=md_test["absqh"][0], width_ratio=math.sqrt(S[k, k] / S[0, 0]),
                                                chiabs_v=float(md_test["qv2"][0] - md_test["absqv"][0] ** 2), chiabs_h=float(md_test["qh2"][0] - md_test["absqh"][0] ** 2))
        # the sampled histogram of |q_v| and q_h (for the figure) and the predicted densities on their grids
        qv = (V[:, CHAINS // 2:].double().reshape(-1, n_v) @ torch.tensor(u1)).numpy(); qh = (H[:, CHAINS // 2:].double().reshape(-1, n_h) @ torch.tensor(v1)).numpy()
        hv, ev_ = np.histogram(qv, bins=60, range=(-rc["grid_v"][-1], rc["grid_v"][-1]), density=True); hh, eh_ = np.histogram(qh, bins=60, range=(-rc["grid_h"][-1], rc["grid_h"][-1]), density=True)
        rec["histograms"] = dict(qv_edges=ev_.tolist(), qv_density=hv.tolist(), qh_edges=eh_.tolist(), qh_density=hh.tolist(),
                                 pred_qv_grid=rc["grid_v"][::4].tolist(), pred_qv_density=(rc["p_v"] / (rc["grid_v"][1] - rc["grid_v"][0]))[::4].tolist(),
                                 pred_qh_grid=rc["grid_h"][::4].tolist(), pred_qh_density=(rc["p_h"] / (rc["grid_h"][1] - rc["grid_h"][0]))[::4].tolist())
        rec["quasipotential_seconds"] = time.time() - t2
        rec["seconds"] = time.time() - t0
        jdump(rec, path); claim.unlink(missing_ok=True)
        log(f"row {rid}: w_shared {inst['weff_shared']:.3f} w_machine {pred['weff_machine']:.3f} | F1 beta' {fits['F1']['beta_prime']:.3f} z {fits['F1']['held_out']['all_mean_abs_z']:.2f} | "
            f"F2 z {fits['F2']['held_out']['all_mean_abs_z']:.2f} | F4a c {fits['F4a']['c']:.3f} (A {pred['c_A']:.3f}, B {pred.get('c_B', float('nan')):.3f}) beta' {fits['F4a']['beta_prime']:.3f} (t_v {ref['t_v']:.3f}) z {fits['F4a']['held_out']['all_mean_abs_z']:.2f} | "
            f"F4 c {fits['F4']['c']:.3f} z {fits['F4']['held_out']['all_mean_abs_z']:.2f} | chi_v {S[0, 0]:.2f} (qp {rc['chi_v']:.2f}) chi_h {S[k, k]:.2f} (qp {rc['chi_h']:.2f}) | {rec['seconds']:.0f}s")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2 (i): the exact first-order dressing on the enumerable instances against the mean-field quasipotential
# ---------------------------------------------------------------------------------------------------------------------
def cmd_exact(a):
    import torch
    torch.set_num_threads(1)
    from clln_edges import rkm_noneq as Q
    from experiments import e4_fss_theory as F
    out = []
    for (n_v, n_h) in EXACT_SHAPES:
        for seed in EXACT_SEEDS:
            for w in WEFF:
                t0 = time.time()
                c, Wm, w_shared = set_shared_weff(n_v, n_h, w, seed)
                sc = Q.rbm_scale(n_v, n_h, SIGMA0, BETA); Wr = Wm * sc
                ch0 = Q.LogisticChain(Wr, beta_h=1.0, beta_v=1.0); ps0 = F.phase_states(ch0)
                phi, src = F.first_order_phi(ch0, None, ps0)
                U, S, Vt = np.linalg.svd(Wr.numpy(), full_matrices=False); u1, v1 = U[:, 0], Vt[0]
                Sh = ps0["Sh"].numpy(); Sv = ps0["Sv"].numpy(); pi_h0 = ps0["pi_h"]
                qh = Sh @ v1
                # the mean-field quasipotential's first-order dressing per unit eps along the mode: phi1 = g q_h^2 / (beta_h (1 + g)) at beta = 1, with the
                # bulk-renormalized slopes (derivation.md eq. 13); also the full reduced-chain prediction of ln pi_h(q_h) at eps = 0 and the finite-eps Gaussian a2
                F_h, F_v, bf = mode_maps(ch0, u1, v1, S)
                K_h, K_v = slopes(F_h), slopes(F_v); g = K_h * K_v
                a2_pred = g / (1 + g) if g < 1 else float("nan")
                # the weighted least-squares fit of phi(h) to a2 (q_h^2 - <q_h^2>) + a4 (q_h^4 - <q_h^4>) under pi_h0
                X = np.stack([qh ** 2 - pi_h0 @ qh ** 2, qh ** 4 - pi_h0 @ qh ** 4], 1); Wt = np.sqrt(pi_h0)
                coef, *_ = np.linalg.lstsq(X * Wt[:, None], phi * Wt, rcond=None)
                fit = X @ coef; var_phi = float(pi_h0 @ (phi - pi_h0 @ phi) ** 2); var_res = float(pi_h0 @ (phi - fit - pi_h0 @ (phi - fit)) ** 2)
                X1 = (qh ** 2 - pi_h0 @ qh ** 2)[:, None]; coef1, *_ = np.linalg.lstsq(X1 * Wt[:, None], phi * Wt, rcond=None)
                fit1 = X1 @ coef1; var_res1 = float(pi_h0 @ (phi - fit1 - pi_h0 @ (phi - fit1)) ** 2)
                # the same with the exact finite-eps shift ln pi_h(eps) - ln pi_h(0), per unit eps
                rec = dict(n_v=n_v, n_h=n_h, seed=seed, w_target=w, weff_shared=w_shared, s1=float(S[0]), K_h=K_h, K_v=K_v, g=g, r_h=bf["r_h"], r_v=bf["r_v"],
                           a2_pred_first_order=a2_pred, a2_fit=float(coef[0]), a4_fit=float(coef[1]), a2_fit_quadratic_only=float(coef1[0]),
                           frac_var_explained_q2q4=1 - var_res / var_phi if var_phi > 0 else float("nan"), frac_var_explained_q2=1 - var_res1 / var_phi if var_phi > 0 else float("nan"),
                           cos_phi_q2=float(phi @ X1[:, 0] / (np.linalg.norm(phi) * np.linalg.norm(X1[:, 0]) + 1e-300)), eps=[])
                for eps in EXACT_EPS:
                    ch = Q.LogisticChain(Wr, beta_h=1.0 + eps, beta_v=1.0); ps = F.phase_states(ch)
                    d = np.log(ps["pi_h"]) - np.log(pi_h0); d = d - float(pi_h0 @ d)
                    coef_e, *_ = np.linalg.lstsq(X * Wt[:, None], d * Wt, rcond=None)
                    # the Gaussian-level finite-eps prediction of the quadratic coefficient: a2(eps) = (1/2)(1 / chi^(bv) - 1 / chi(eps)) with the slopes K_h (1 + eps)
                    Kh_e = K_h * (1 + eps); g_e = Kh_e * K_v; Rh0 = F_h(0.0)[1]; Rv0 = F_v(0.0)[1]
                    a2_gauss = float("nan")
                    if g_e < 1 and g < 1:
                        chi_e = (Kh_e ** 2 * Rv0 + Rh0) / (1 - g_e ** 2); chi_bv = (K_h ** 2 * Rv0 + Rh0) / (1 - g ** 2)
                        a2_gauss = 0.5 * (1 / chi_bv - 1 / chi_e) / eps
                    # the nearest F4 Gibbs state's KL per site from fits/*.json is on the probit and circuit machines; here the logistic two-temperature
                    # exact KL of pi_B to the F4 family on the same instance would need the fss fit (kept for the table from fits/*.json at this shape)
                    rec["eps"].append(dict(eps=eps, a2_exact_per_eps=float(coef_e[0]) / eps, a4_exact_per_eps=float(coef_e[1]) / eps, a2_gauss_per_eps=a2_gauss,
                                           resid_rel_first_order=float(np.linalg.norm(d - eps * phi) / np.linalg.norm(eps * phi))))
                rec["seconds"] = time.time() - t0
                out.append(rec)
                print(f"{n_v}x{n_h} s{seed} w {w}: g {g:.3f} a2 pred {a2_pred:.3f} fit {coef[0]:.3f} (q2 only {coef1[0]:.3f}) frac {rec['frac_var_explained_q2q4']:.2f} cos {rec['cos_phi_q2']:.2f} | "
                      + " ".join(f"eps {e['eps']}: a2 {e['a2_exact_per_eps']:.3f} gauss {e['a2_gauss_per_eps']:.3f}" for e in rec["eps"]) + f" {time.time() - t0:.0f}s", flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / "exact.json")


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: the stored series of the landed off-diagonal rows
# ---------------------------------------------------------------------------------------------------------------------
def load_metrics(d):
    rows = list(csv.DictReader(open(Path(d) / "metrics.csv")))
    M = {k: np.array([float(r[k]) if r[k] not in ("", "nan", "None") else np.nan for r in rows]) for k in rows[0]}
    return M, jload(Path(d) / "config.json")


def bulk_r(arm, n_v, n_h):
    """The layers' bulk conditional variances at the init: the probit machines (paper, rbm_t) r = 1 - (2/pi) asin(D^2 / (1 + D^2)), D^2 = pi beta / 2 (0.914);
    the logistic RBM (rbm_pcd) at the Bachtis init (the fss driver's layer_factors)."""
    from experiments import e4_fss_theory as F
    f = F.layer_factors("rbm" if arm == "rbm_pcd" else "probit", n_v, n_h)
    return f["r_v"], f["r_h"]


def part3_series(d):
    M, cfg = load_metrics(d)
    n_v, n_h, arm = cfg["n_v"], cfg["nh"], cfg["arm"]
    x = n_v / n_h
    r_v, r_h = bulk_r(arm, n_v, n_h)
    # the unit-vector gain ratio: the circuit and matched RBM rho_q = beta_h / beta_v = sqrt(N_h / N_v); the logistic RBM rho_q = r_h / r_v (both from the thread's law)
    rho_q = math.sqrt(n_h / n_v) if arm in ("paper", "rbm_t") else r_h / r_v
    fin = np.isfinite(M["chi_u1"]) & np.isfinite(M.get("chih_u1", M["chi_u1"]))
    chi_v = M["chi_u1"][fin] * n_v; chi_h = M["chih_u1"][fin] * n_h; w = M["weff_u1"][fin]; step = M["step"][fin]
    mabs_v = M["mabs_u1"][fin] * n_v; mabs_h = M["mabsh_u1"][fin] * n_h       # stored per-spin means times N = mean |q| in unit-vector units... (q = u . s; m_stored = q / N)
    chiabs_v = M["chiabs_u1"][fin] * n_v; chiabs_h = M["chiabsh_u1"][fin] * n_h
    # the covariance under the slaving identity with the estimator's pi_B pairing (q_v drawn from q_h): C = K_v chi_h, chi_v = K_v^2 chi_h + r_v
    C = np.sqrt(np.clip(chi_v - r_v, 0, None) * chi_h)
    C_abs = np.sqrt(np.clip(chiabs_v - r_v, 0, None) * chiabs_h)
    wq = 1 / math.sqrt(rho_q)
    out = dict(id=Path(d).name, arm=arm, n_v=n_v, n_h=n_h, x=x, rho_q=rho_q, r_v=r_v, r_h=r_h, weight_q=wq, step=step.tolist(), w=w.tolist(), chi_v=chi_v.tolist(), chi_h=chi_h.tolist(),
               mabs_v=mabs_v.tolist(), mabs_h=mabs_h.tolist(), chiabs_v=chiabs_v.tolist(), chiabs_h=chiabs_h.tolist(), cov_slaved=C.tolist(),
               V_plus=(chi_v + wq ** 2 * chi_h + 2 * wq * C).tolist(), V_minus=(chi_v + wq ** 2 * chi_h - 2 * wq * C).tolist(),
               V_sum=(chi_v + x * chi_h + 2 * math.sqrt(x) * C).tolist(), V_diff=(chi_v + x * chi_h - 2 * math.sqrt(x) * C).tolist(),
               Vabs_plus=(chiabs_v + wq ** 2 * chiabs_h + 2 * wq * C_abs).tolist(), Vabs_minus=(chiabs_v + wq ** 2 * chiabs_h - 2 * wq * C_abs).tolist(),
               resid_B=(np.clip(chi_v - C ** 2 / np.maximum(chi_h, 1e-12), 0, None)).tolist())
    # the per-layer FDR temperatures stored by the non-equilibrium scout's analysis (rows[].fdr), when this row is there
    return out


def cmd_part3(a):
    rows = []
    fdr_rows = {}
    an = ROOTS["noneq"] / "analysis.json"
    if an.exists():
        for r in jload(an)["rows"]:
            fdr_rows[r["id"]] = r.get("fdr", [])
    for name, root in ROOTS.items():
        for p in sorted((root / "runs").glob("*/metrics.csv")):
            d = p.parent
            if any(t in d.name for t in ("bench", "smoke", "pilot")) or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
                continue
            cfg = jload(d / "config.json")
            if cfg["n_v"] == cfg["nh"] or cfg.get("sigma_q", 0) or cfg.get("freeze_bias", False):
                continue
            try:
                s = part3_series(d)
            except Exception as e:  # noqa: BLE001
                print("skip", d.name, e); continue
            s["root"] = name; s["fdr"] = fdr_rows.get(d.name, [])
            rows.append(s)
            print(f"{name} {d.name}: n {len(s['w'])} w {s['w'][0]:.2f}..{s['w'][-1]:.2f} rho_q {s['rho_q']:.3f}", flush=True)
    jdump(dict(generated=utcnow(), n=len(rows), rows=rows), ROOT / "part3_series.json")


# ---------------------------------------------------------------------------------------------------------------------
# declarations, coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    import torch
    torch.set_num_threads(1)
    path = ROOT / "declared.json"
    if path.exists() and not a.force:
        print("declared.json exists; use amend"); return
    preds = []
    for (n_v, n_h) in SHAPES:
        for seed in SEEDS:
            for w in WEFF:
                inst = instance(n_v, n_h, w, seed)
                for m in MACHINES:
                    ch = inst["fam"][m]; Wr, ref = ref_coupling(ch)
                    p = dressing_predictions(ch, inst["U"][:, 0], inst["V"][:, 0], inst["S"], ref)
                    preds.append(dict(row=row_id(n_v, n_h, w, m, seed), machine=m, n_v=n_v, n_h=n_h, w_target=w, seed=seed, weff_shared=inst["weff_shared"],
                                      **{k: v for k, v in p.items()}))
                print(f"predicted {n_v}x{n_h} s{seed} w {w}", flush=True)
    dec = dict(declared_at=utcnow(), task="clln-e4-rkm-description", base="main 41986177",
               part1=dict(
                   shapes=SHAPES, weff=WEFF, seeds=SEEDS, machines=MACHINES, chains=CHAINS, sweeps=SWEEPS, burn=BURN, phase="pi_B (the state after the visible half step; the dressing on the hidden layer)",
                   families="F1 one temperature beta' on W_ref; F2 per-node scales D_v W_ref D_h; F4a = F1 + c W_ref^T W_ref; F4 = F2 + c W_ref^T W_ref; fields fixed at 0 by the planted instance's spin-flip symmetry",
                   method="moment matching = the exponential family's likelihood gradient zero: persistent-chain stochastic approximation (128 model chains, 4 sweeps per iteration, Adam on log scales and c, Polyak average over the last quarter), the dressing sampled exactly through an auxiliary Gaussian layer; training half chains 0..63, held-out half 64..127",
                   predictions=dict(
                       scale="c_A = (beta_h - beta_v) / (beta_h (1 + g)) with g = w_eff^2 the machine's bare round-trip gain along u1 (derivation.md eq. 13: the quadratic observable's resolvent is (1 - g) / (1 - g^2) = 1 / (1 + g), not the linear mode's 1 / (1 - g)); the brief's c_C = (beta_h - beta_v) / (beta_h (1 - g)) is declared as the alternative to be refuted (it changes sign at the onset); c_B is the Gaussian-level finite-difference prediction on the planted mode. Expected: c_fit within 30 percent of c_A below the onset with the sign of beta_h - beta_v on every row, |c_fit - c_A| < |c_fit - c_C| on every row with g > 0.5; above the onset c_fit falls further (the refitted W' absorbs the soft-mode part), c_B closer than c_A where it exists",
                       temperature="F4a's beta' within 5 percent of t_v = sqrt(beta_lin_v / beta_lin_h) (pi_B keeps the visible conditional exactly) below the onset; F1's beta' between t_v and t_h and nearer t_v",
                       ordering="held-out mean |z| over the moment set: F1 > F2 > F4a > F4 on every row for the two-temperature logistic machine (F2 within 20 percent of F1 there: per-node scales carry no two-temperature content); on the circuit F2 < F1 by at least 1.5x (the per-node normalisation M_j is a scale dressing) and F4 < F2 by at least 2x; the discriminating moments are qh2 (chi_h) and qvqh",
                       size="the per-spin numbers (c, beta', the per-site KL) are size-independent at fixed w_eff and ratio between N 200 and N 500 within the seed spread"),
                   per_row_predictions=preds),
               part2=dict(
                   derivation="results/e4_rkm_description/derivation.md: the quasipotential of the bipartite two-temperature block chain to first order in the temperature difference, phi1(m') = sum over the reversed relaxation path of x (K_h / beta_h) m_v (m_h' - F_h(m_v)) (Lecomte's f = s - e form with e = -K_v m_v m_h - eps phi1(m_h) / N_v... the dressed energy a function of the first-updated layer's order parameter), its quadratic coefficient g / (beta_h (1 + g)) per unit eps in q units",
                   exact_check="on the enumerable instances (shapes (4,16), (8,12), (10,10), (12,8), (16,4), seeds 0 and 1, w 0 to 1.5): the exact first-order phi (fss first_order_phi) regressed on q_h^2 and q_h^4 under pi_h^0: a2_fit within 25 percent of g / (1 + g) at w <= 0.8 (bulk-renormalized g); the fraction of phi's variance carried by the function of q_h alone above 0.5 at w >= 0.8 and falling toward the init (where the dressing is the bulk's W^T W); the finite-eps exact a2 within 15 percent of the Gaussian-level a2(eps) at eps 0.02 and 0.1",
                   sampled_check="on Part 1's rows: the reduced chain's chi_v, chi_h within 15 percent of the sampled ones at w <= 0.8 and w >= 1.2 (the Gaussian and the ordered well), within 40 percent at the onset (the finite-size crossover is where the one-mode reduction is weakest), the correlation corr_B within 0.03, the width ratio sqrt(chi_h / chi_v) within 10 percent everywhere, the ordered amplitude |m_v| within 10 percent at w 1.2 and 1.5",
                   kl="the Gaussian-level KL per site over the top 4 modes: F4 below F2 below F1 on the circuit; the dressing's mean energy per site c <T4h> / (N_v + N_h) of the same order as the F1-to-F4 KL difference"),
               part3=dict(
                   reading="stored series: chi_v = chi_u1 N_v, chi_h = chih_u1 N_h (unit-vector units), the covariance under the slaving identity with the estimator's pi_B pairing C = sqrt((chi_v - r_v) chi_h); combinations in per-spin units, N_v-normalized: V_plus = N_v var(m_v + m_h / sqrt(rho)), V_minus = N_v var(m_v - m_h / sqrt(rho)), V_sum, V_diff unweighted; rho the per-spin gain ratio, sqrt(x) for the circuit and matched RBM, x r_h / r_v for the logistic RBM",
                   prediction="(i) V_minus of the circuit and matched-RBM rows stays at the fresh-noise level r_v + sqrt(x)(1 - sqrt g)^2 chi_h through the onset (under 3 at every step where V_plus exceeds 10; no peak), the whole critical enhancement in V_plus = r_v + sqrt(x)(1 + sqrt g)^2 chi_h (its peak 4 chi_v,peak within 20 percent); (ii) the same sqrt(rho) weights on the one-temperature RBM rows do NOT give a flat V_minus (its own slaved residual is the unweighted q_v - q_h, i.e. m_v - sqrt(x) m_h): V_minus,rbm carries (x^(1/4) - 1)^2 sqrt(x) chi_h and peaks with chi_h; (iii) each layer's variance is the equilibrium susceptibility at its own FDR temperature, chi_v (1 - g) = T_eff(v) beta_lin(v) (1 + g x / rho_... the Part S ratio) within 20 percent in the paramagnet; the equilibrium value at the same g is neither layer's, it is V_minus's floor and the geometric mean's level",
                   lecomte="Lecomte's all-to-all statement (sum equilibrium-like, difference enhanced) maps to: the slaved residual (the weighted difference) is thermal, the slow sum carries the enhancement; the enhancement of the two-temperature chain against the one-temperature RBM at the same g is the asymmetry of the layer shares, not an extra fluctuation of the slow mode"),
               compute="CPU only, cores 28 and 29, one single-thread process per lane, CUDA hidden; the cut order rows.txt (w_eff 1.5 last, then ratios 1/2 and 2)",
               amendments=[])
    jdump(dec, path)
    (ROOT / "rows.txt").write_text("\n".join(rows_in_order()) + "\n")
    print("declared", path, len(preds), "row predictions;", len(rows_in_order()), "rows")


def cmd_amend(a):
    dec = jload(ROOT / "declared.json")
    dec.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note))
    jdump(dec, ROOT / "declared.json"); print("amended", len(dec["amendments"]))


def cmd_rows(a):
    (ROOT / "rows.txt").write_text("\n".join(rows_in_order()) + "\n"); print("\n".join(rows_in_order()))


def cmd_coord(a):
    import subprocess
    n = int(subprocess.run("ps -eo args | grep -c '[e]4_rkm_description.py run'", shell=True, capture_output=True, text=True).stdout.strip() or 0)
    doc = dict(agent="clln_edges_rkm_description_agent",
               task="clln-edges E4 (task clln-e4-rkm-description): the new description of the RKM's stationary state at sampled sizes; CPU only, two single-thread lanes on logical cores 28 and 29, no GPU process",
               proc_pattern="e4_rkm_description.py", updated=utcnow(),
               using=dict(cpu_cores=min(n, 2), gpu_procs=0, gpu_note="none: CPU only by the brief"),
               granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="cores 28 and 29 only; every other core and the card are the peers'"),
               requests_to_peer=[], marginal_utility="low: rows are minutes each; two lanes suffice", status=a.note or "")
    jdump(doc, COORD); print("coord", COORD, "lanes", n)


def cmd_status(a):
    rows = sorted((ROOT / "rows").glob("*.json")); claims = sorted((ROOT / "rows").glob("*.claim"))
    plan = (ROOT / "rows.txt").read_text().split() if (ROOT / "rows.txt").exists() else []
    print(f"{len(rows)} of {len(plan)} rows done; {len(claims)} running: {[c.stem for c in claims]}")
    if rows:
        secs = [jload(r)["seconds"] for r in rows[-6:]]
        print(f"last rows {np.mean(secs):.0f} s each")


def main(argv=None):
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("declare"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.set_defaults(fn=cmd_amend)
    s = sub.add_parser("rows"); s.set_defaults(fn=cmd_rows)
    s = sub.add_parser("run"); s.add_argument("--row", nargs="+", required=True); s.add_argument("--fresh", action="store_true"); s.add_argument("--control", action="store_true"); s.set_defaults(fn=cmd_run)
    s = sub.add_parser("exact"); s.set_defaults(fn=cmd_exact)
    s = sub.add_parser("part3"); s.set_defaults(fn=cmd_part3)
    s = sub.add_parser("coord"); s.add_argument("--note", default=""); s.set_defaults(fn=cmd_coord)
    s = sub.add_parser("status"); s.set_defaults(fn=cmd_status)
    for name in ("analyze", "figures"):
        s = sub.add_parser(name); s.set_defaults(fn=lambda a, n=name: __import__("experiments.e4_rkm_description_analysis", fromlist=[n]).__dict__["cmd_" + n](a))
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
