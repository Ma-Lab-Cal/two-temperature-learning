"""Task e4-cascade: the mean-field learning flow of the product rule continued through the learning cascade.

Base: e4-th-slope's K-mode flow (e4ts_flow3: the data term exact over all training rows; the model term a K-coordinate reduced chain for every
slow pair of W, Gaussian half-steps with the exact conditional means and covariances summed over the units, per-unit gains and biases, plus the
per-unit linear-Gaussian bulk), which e4-th-slope and the second held-out round stopped at the first transition's reading (e = 0.2). Here the
flow runs on: every pair whose w_eff reaches W_ON joins the chain (up to K_MAX), the earlier pairs stay in it with their saturated units,
and every block records, per slow pair k,
  w_k        sqrt(<beta_h><beta_v>) lambda_k (the rows' w_eff, layer-mean gains)
  rho_v,k    the pattern-weighted slope factor sum_i u_ki^2 slope_i / slope_para (the rows' rhov_pk; slope_i the unit's chain-averaged slope,
  rho_h,k    slope_para the zero-field slope at the same fast variance), and likewise for the hidden layer
  g_k        the renormalized loop gain w_k^2 rho_v,k rho_h,k (the onset condition: mode k orders where g_k reaches about one)
  e_k, m_v,k, m_h,k  the chain's time-mean ordered energy and overlaps of the pair
  align_kb   the overlap of the pair's left singular vector with data direction b (the top eigenvectors of <x x^T>)
and, every heat_every updates, the per-unit linear-Gaussian heat and linearized entropy production (e4ts_flow3.heat_adiabatic).
"""
from __future__ import annotations

import json
import math
import sys
import time

import numpy as np
from scipy import special

import e4c_lgfast
e4c_lgfast.install()
import e4ts_flow3 as F3
from e4ts_flow import Machine, unit_beta, data_moment, smoothed  # noqa: F401


class FastKChain(F3.KChain):
    """e4ts_flow3.KChain with the probit half-step's smoothed law in closed form, f_V(x) = erf((sqrt(pi)/2) x / sqrt(1 + pi V / 2))
    (the Gaussian average of erf(sqrt(pi) (x + sqrt(V) z) / 2), exact), instead of the 4001-point table lookup; the logistic law keeps the table."""

    def __init__(self, law, P, E, Kv, Kh, c_v, c_h, V_v, V_h):
        super().__init__(law, P, E, Kv, Kh, c_v, c_h, V_v, V_h)
        self.law = law; self.cv_ = math.sqrt(math.pi) / 2 / math.sqrt(1 + math.pi * V_v / 2); self.ch_ = math.sqrt(math.pi) / 2 / math.sqrt(1 + math.pi * V_h / 2)

    def _half(self, m_in, Kout, Pout, c_out, tab, rng):
        if self.law != "probit":
            return super()._half(m_in, Kout, Pout, c_out, tab, rng)
        arg = (m_in @ (Kout * Pout)) + c_out[None]
        mu = special.erf((self.ch_ if tab is self.th else self.cv_) * arg)
        N = Pout.shape[1]
        mean = mu @ Pout.T / N
        w = 1 - mu ** 2
        cov = np.einsum("bj,kj,lj->bkl", w, Pout, Pout) / N ** 2
        L = np.linalg.cholesky(cov + 1e-14 * np.eye(cov.shape[1])[None])
        z = rng.standard_normal(mean.shape)
        return np.clip(mean + np.einsum("bkl,bl->bk", L, z), -1, 1), arg


F3.KChain = FastKChain


def slope_para(law, V):
    tab = smoothed(law, V)
    return float(np.interp(0.0, tab[0], tab[3]))


def flow(mach, X, xi, W0, rate, t_max=14000, k_max=4, w_on=0.85, w_lo=0.8, block_para=20, block_ord=20, heat_every=500, n_modes=6,
         seed=0, log=None, snap_every=0, n_chains=128, heat_chains=1024, n_moment=2000):
    F3.K_MAX = k_max; F3.W_ON = w_on
    W = W0.copy(); nv, nh = W.shape; a = np.zeros(nv); b = np.zeros(nh)
    C = X.T @ X / X.shape[0]; lam_d, _ = np.linalg.eigh(C)
    # the rows' data directions (rkm_collapse: the normalized data mean, then the covariance modes in order)
    mean_dir = X.mean(0) / np.linalg.norm(X.mean(0)); lc, Ec = np.linalg.eigh(np.cov(X.T)); Ec = Ec[:, np.argsort(lc)[::-1]]
    Ud = np.concatenate([mean_dir[:, None], Ec[:, :n_modes - 1]], 1)
    vecs = {}
    mdl = F3.Model(mach.law, X, xi, seed=seed, n_chains=n_chains, n_moment=n_moment)
    t = 0; V = (0.1, 0.1); hist = []; heats = []; snaps = {}
    t0 = time.time()
    P0 = F3.heat0(mach, W0)
    while t <= t_max:
        k_h, k_v = mach.gains(W, a, b); bh_u, bv_u = unit_beta(mach.law, k_h), unit_beta(mach.law, k_v)
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        wmean = math.sqrt(float(bh_u.mean() * bv_u.mean()))
        w_all = wmean * s[:8]
        al = np.abs(U[:, :8].T @ Ud)                                            # (8 pairs, n_modes)
        Gd, xd, md = data_moment(mach, X, W, a, b)
        rec = dict(step=t, w_all=w_all.tolist(), align=al.round(4).tolist(), a_rms=float(np.sqrt((a ** 2).mean())), b_rms=float(np.sqrt((b ** 2).mean())),
                   kh_mean=float(k_h.mean()), kv_mean=float(k_v.mean()))
        if w_all[0] < w_lo:
            Gm, Mv, Mh, info = mdl.para(W, a, b, bh_u, bv_u, V); info["K"] = 0; dt = block_para
            sp_h, sp_v = slope_para(mach.law, info["V_h"]), slope_para(mach.law, info["V_v"])
            rec.update(K=0, e=0.0, V_h=info["V_h"], V_v=info["V_v"])
        else:
            Gm, Mv, Mh, info = mdl.ordered(W, a, b, bh_u, bv_u, V[0], V[1], return_units=True); dt = block_ord
            K = info["K"]
            sp_h, sp_v = slope_para(mach.law, info["V_h"]), slope_para(mach.law, info["V_v"])
            sl_v = info["bb_v_u"] / bv_u / sp_v; sl_h = info["bb_h_u"] / bh_u / sp_h
            rho_v = [(U[:, k] ** 2) @ sl_v for k in range(K)]; rho_h = [(Vt[k] ** 2) @ sl_h for k in range(K)]
            rec.update(K=K, e=info["e"], e_k=info["e_k"], w_k=info["w_k"], rho_v=rho_v, rho_h=rho_h,
                       g_k=[info["w_k"][k] ** 2 * rho_v[k] * rho_h[k] for k in range(K)], m_v1=info["m_v"], m_h1=info["m_h"],
                       V_h=info["V_h"], V_v=info["V_v"], slope_v_mean=float(sl_v.mean()), slope_h_mean=float(sl_h.mean()))
        V = (info["V_h"], info["V_v"])
        if heat_every and t % heat_every == 0:
            Hh = F3.heat_adiabatic(mach, X, xi, W, a, b, seed=seed + t, n_chains=heat_chains)
            heats.append(dict(step=t, Q=Hh["Q"] / P0["Q"], slin=Hh["slin"] / P0["slin"], e=Hh["e"], e_k=Hh["e_k"], K=Hh["K"], w_k=Hh["w_k"], s=Hh["s"]))
            rec["heat"] = heats[-1]
        if snap_every and t % snap_every == 0:
            snaps[t] = (W.copy(), a.copy(), b.copy())
        if t % 100 == 0:
            vecs[t] = dict(U=U[:, :8].astype(np.float32), s=s[:8].copy(), Vt=Vt[:8].astype(np.float32), wmean=wmean)
        rec["sec"] = time.time() - t0
        hist.append(rec)
        if log:
            log(rec)
        c = 0.5 * rate * dt
        W = W + c * (Gd - Gm); a = a + c * (xd - Mv); b = b + c * (md - Mh)
        t += dt
    return dict(hist=hist, heats=heats, W=W, a=a, b=b, P0=P0, snaps=snaps, data_eig=lam_d[::-1][:n_modes].tolist(), vecs=vecs, Ud=Ud)


def run_machine(spec, seed, inputs, X, out, t_max, k_max=4, heat_every=500, n_chains=128, rate=1.2750000000000002e-06):
    """inputs: dict(W0, k_h, k_v, law, circuit) as e4b2_predict.inputs returns them."""
    import e4ts_predict as TS
    mach = Machine(inputs["law"], inputs["k_h"], inputs["k_v"], None if inputs["circuit"] is None else (inputs["circuit"]["beta"], inputs["circuit"]["g_leak"]))
    xi = TS.visible_pattern(X)
    fh = open(str(out) + ".log", "w")

    def log(r):
        if r["step"] % 100 == 0:
            fh.write(json.dumps({k: (np.round(v, 4).tolist() if isinstance(v, (list, np.ndarray)) else v) for k, v in r.items() if k != "align"}) + "\n"); fh.flush()
    res = flow(mach, X, xi, inputs["W0"], rate * spec.get("rate_factor", 1.0), t_max=t_max, k_max=k_max, heat_every=heat_every, seed=seed, log=log, n_chains=n_chains)
    json.dump(dict(spec=spec, seed=seed, hist=res["hist"], heats=res["heats"], data_eig=res["data_eig"], P0={k: float(v) for k, v in res["P0"].items() if np.isscalar(v)}),
              open(out, "w"), default=float)
    steps = sorted(res["vecs"]); V = res["vecs"]
    np.savez_compressed(str(out).replace(".json", "_vecs.npz"), steps=np.array(steps), U=np.stack([V[t]["U"] for t in steps]), s=np.stack([V[t]["s"] for t in steps]),
                        Vt=np.stack([V[t]["Vt"] for t in steps]), wmean=np.array([V[t]["wmean"] for t in steps]), Ud=res["Ud"], W_end=res["W"], a_end=res["a"], b_end=res["b"])
    return res
