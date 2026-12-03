"""Task e4-th-slope: the mean-field learning flow with the biases (version 2; ts_flow.py is version 1, kept for the record).

The product rule of every machine class (rkm_disorder.Run.update; the circuit's twin rule reduces to the same form on binarized states):
    dW = (rate/2) (<x mu_h(x)^T>_data - <v' h^T>_PCD),  da = (rate/2) (<x>_data - <v'>_PCD),  db = (rate/2) (<mu_h(x)>_data - <h>_PCD),
with the persistent pair (v', h) the phase after the visible half-step (pi_B). Data terms exact (the data matrix and the hidden conditional
means). Model terms at the current parameters, chains stationary:
    paramagnet (w < w_lo): naive mean field for the (small) bias-driven means M_v, M_h, linear-Gaussian fluctuations:
        E_B[v h^T] = M_v M_h^T + B_v W C_h   (C_h the per-unit LG hidden covariance, ts_lg)
    through and past the transition: the ordering mode (top pair of W, unit patterns p, eta with mean square 1) from the one-slow-coordinate
    chain with per-unit bias offsets (BiasChain, below; e4-mf-class rc.py generalized to the learned patterns and biases), the bulk LG:
        E_B[v h^T] = E_t[mu_v(t) mu_h(t-1)^T] + B_v W_mode N_h + B_v W_bulk C_h,bulk
The flow stops when the chain's time-mean ordered energy e (the training rows' protocol: chains from data rows, 300 sweeps, 75 discarded,
e = mean over chains of the product of the time means) reaches e_stop; the parameters are interpolated to the crossing."""
import math
import numpy as np
from scipy import special
from scipy.optimize import brentq
import ts_lg as LGH
from ts_flow import Machine, unit_beta, data_moment, smoothed, unit_slope_noise, SQ2PI  # noqa: F401
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import theory_lg as LG  # noqa: E402


class BiasChain:
    """the overlaps m_v = p.v / N_v, m_h = eta.h / N_h of the ordering mode as a two-step Markov chain: given m_v the hidden overlap is Gaussian
    with the exact conditional mean (1/N_h) sum_j eta_j f_V(K_h eta_j m_v + c_h,j) and variance (1/N_h^2) sum_j eta_j^2 [1 - f_V(.)^2]
    (the CLT over the units; 'marg' per-unit variance, the convention fixed on the held-out task's development check); likewise the visible step.
    f_V(x) = E f(x + sqrt(V) z) carries the bulk's fast field variance V. c the bias offsets in unit-slope units (beta a, beta b)."""

    def __init__(self, law, p, eta, Kv, Kh, c_v, c_h, V_v, V_h, grid=np.linspace(-1.05, 1.05, 701)):
        self.mg = grid
        xv, fv, _, _ = smoothed(law, V_v); xh, fh, _, _ = smoothed(law, V_h)
        self.tv, self.th = (xv, fv), (xh, fh)
        self.p, self.eta, self.Kv, self.Kh, self.c_v, self.c_h = p, eta, Kv, Kh, c_v, c_h
        Ah = np.interp(Kh * np.outer(grid, eta) + c_h[None], xh, fh)            # (G, N_h) hidden means given m_v
        Av = np.interp(Kv * np.outer(grid, p) + c_v[None], xv, fv)
        nh, nv = eta.size, p.size
        self.Mh = Ah @ eta / nh; self.Sh = np.sqrt(np.maximum((1 - Ah ** 2) @ (eta ** 2), 0)) / nh
        self.Mv = Av @ p / nv; self.Sv = np.sqrt(np.maximum((1 - Av ** 2) @ (p ** 2), 0)) / nv

    def run(self, m_v0, n_sweeps, rng):
        mg = self.mg; mv = np.asarray(m_v0, float).copy(); B = mv.size
        XV = np.empty((n_sweeps + 1, B)); XH = np.empty((n_sweeps, B)); XV[0] = mv
        for t in range(n_sweeps):
            mh = np.clip(np.interp(mv, mg, self.Mh) + np.interp(mv, mg, self.Sh) * rng.standard_normal(B), -1, 1)
            mv = np.clip(np.interp(mh, mg, self.Mv) + np.interp(mh, mg, self.Sv) * rng.standard_normal(B), -1, 1)
            XH[t] = mh; XV[t + 1] = mv
        return XV, XH                                                             # XV[t] generated XH[t], which generated XV[t+1]


def top_pair(W, xi):
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    sg = 1.0 if U[:, 0] @ xi >= 0 else -1.0
    return U[:, 0] * sg, Vt[0] * sg, s[0]


class Model:
    """model moments and chain readings at (W, a, b)."""

    def __init__(self, law, X, xi, n_chains=256, n_sweeps=300, burn=75, seed=0, n_moment=4000):
        self.law, self.X, self.xi, self.B, self.T, self.burn, self.nm = law, X, xi, n_chains, n_sweeps, burn, n_moment
        self.rng = np.random.default_rng(seed)

    def ordered(self, W, a, b, beta_h, beta_v, V_h, V_v):
        law = self.law; nv, nh = W.shape
        u1, v1, lam = top_pair(W, self.xi); p, eta = u1 * math.sqrt(nv), v1 * math.sqrt(nh)
        bh, bv = float(np.mean(beta_h)), float(np.mean(beta_v))
        # per-unit gains enter the mode's argument of each unit (circuit); the layer-mean gain sets w
        Kh_u = beta_h * lam * math.sqrt(nv / nh); Kv_u = beta_v * lam * math.sqrt(nh / nv)
        w = math.sqrt(bh * bv) * lam
        ch = BiasChain(law, p * Kv_u / Kv_u.mean(), eta * Kh_u / Kh_u.mean(), float(Kv_u.mean()), float(Kh_u.mean()), beta_v * a, beta_h * b, V_v, V_h)
        ch.p, ch.eta = p, eta
        # the chain's overlap tables must use the plain patterns for the overlap and the gain-weighted ones for the argument
        xv, fv = ch.tv; xh, fh = ch.th; mg = ch.mg
        Ah = np.interp(Kh_u[None] * np.outer(mg, eta) + (beta_h * b)[None], xh, fh); Av = np.interp(Kv_u[None] * np.outer(mg, p) + (beta_v * a)[None], xv, fv)
        ch.Mh = Ah @ eta / nh; ch.Sh = np.sqrt(np.maximum((1 - Ah ** 2) @ (eta ** 2), 0)) / nh
        ch.Mv = Av @ p / nv; ch.Sv = np.sqrt(np.maximum((1 - Av ** 2) @ (p ** 2), 0)) / nv
        m0 = self.rng.choice(self.X @ p / nv, self.B, replace=True)
        XV, XH = ch.run(m0, self.T, self.rng)
        xv_r, xh_r = XV[1 + self.burn:], XH[self.burn:]                           # the recorded sweeps (state after each sweep)
        e = float((xv_r.mean(0) * xh_r.mean(0)).mean())
        mv_abs, mh_abs = float(np.abs(xv_r.mean(0)).mean()), float(np.abs(xh_r.mean(0)).mean())
        var_v, var_h = float(xv_r.var(0).mean()), float(xh_r.var(0).mean())
        # the PCD pair: h from v (XV[t]) -> XH[t]; v' from XH[t] -> XV[t+1]
        mvp = XV[self.burn:-1].ravel(); mhs = XH[self.burn:].ravel()
        sel = self.rng.choice(mvp.size, min(self.nm, mvp.size), replace=False); mvp, mhs = mvp[sel], mhs[sel]
        _, _, nvt, svt = smoothed(law, V_v); _, _, nht, sht = smoothed(law, V_h)
        A_arg = np.outer(mhs, Kv_u * p) + (beta_v * a)[None]; B_arg = np.outer(mvp, Kh_u * eta) + (beta_h * b)[None]
        A = np.interp(A_arg, xv, fv); Bm = np.interp(B_arg, xh, fh)
        G_mean = A.T @ Bm / A.shape[0]
        Mv, Mh = A.mean(0), Bm.mean(0)
        n_v = np.interp(A_arg, xv, nvt).mean(0); bb_v = beta_v * np.interp(A_arg, xv, svt).mean(0)
        n_h = np.interp(B_arg, xh, nht).mean(0); bb_h = beta_h * np.interp(B_arg, xh, sht).mean(0)
        Wm = lam * np.outer(u1, v1); Wb = W - Wm
        r = LGH.lg_hetero(Wb, bb_h, bb_v, n_h, n_v)
        G = G_mean + (bb_v[:, None] * Wm) * n_h[None, :] + bb_v[:, None] * (Wb @ r["Ch"])
        info = dict(w=w, lam=lam, e=e, m_v=mv_abs, m_h=mh_abs, s=mh_abs / max(mv_abs, 1e-12), var_v=var_v, var_h=var_h,
                    Kv=float(Kv_u.mean()), Kh=float(Kh_u.mean()), V_h=float((beta_h ** 2 * r["VFh"]).mean()), V_v=float((beta_v ** 2 * r["VFv"]).mean()),
                    kurt_v=float((p ** 4).mean()), kurt_h=float((eta ** 4).mean()), a_rms=float(np.sqrt((a ** 2).mean())), b_rms=float(np.sqrt((b ** 2).mean())))
        return G, Mv, Mh, info

    def para(self, W, a, b, beta_h, beta_v, V, iters=40):
        law = self.law; nv, nh = W.shape
        Vh, Vv = V
        for _ in range(iters):
            xv, fv, nvt, svt = smoothed(law, Vv); xh, fh, nht, sht = smoothed(law, Vh)
            Mv = np.zeros(nv); Mh = np.zeros(nh)
            for _ in range(30):                                                    # naive mean field of the bias-driven means
                Mh = np.interp(beta_h * (W.T @ Mv + b), xh, fh); Mv = np.interp(beta_v * (W @ Mh + a), xv, fv)
            av_ = beta_v * (W @ Mh + a); ah_ = beta_h * (W.T @ Mv + b)
            n_v, bb_v = np.interp(av_, xv, nvt), beta_v * np.interp(av_, xv, svt); n_h, bb_h = np.interp(ah_, xh, nht), beta_h * np.interp(ah_, xh, sht)
            r = LGH.lg_hetero(W, bb_h, bb_v, n_h, n_v)
            Vh_new, Vv_new = float((beta_h ** 2 * r["VFh"]).mean()), float((beta_v ** 2 * r["VFv"]).mean())
            done = abs(Vh_new - Vh) < 1e-9 and abs(Vv_new - Vv) < 1e-9
            Vh, Vv = 0.5 * (Vh + Vh_new), 0.5 * (Vv + Vv_new)
            if done:
                break
        G = np.outer(Mv, Mh) + bb_v[:, None] * (W @ r["Ch"])
        return G, Mv, Mh, dict(V_h=Vh, V_v=Vv, e=0.0)


def flow(mach, X, xi, W0, rate, e_stop=0.2, w_lo=0.8, block_para=20, block_ord=10, max_steps=9000, log=None, seed=0, biases=True):
    W = W0.copy(); nv, nh = W.shape; a = np.zeros(nv); b = np.zeros(nh)
    mdl = Model(mach.law, X, xi, seed=seed)
    t = 0; V = (0.1, 0.1); prev = None; hist = []
    while t < max_steps:
        k_h, k_v = mach.gains(W, a, b); bh_u, bv_u = unit_beta(mach.law, k_h), unit_beta(mach.law, k_v)
        lam = np.linalg.svd(W, compute_uv=False)[0]; w = math.sqrt(float(bh_u.mean() * bv_u.mean())) * lam
        Gd, xd, md = data_moment(mach, X, W, a, b)
        if w < w_lo:
            Gm, Mv, Mh, info = mdl.para(W, a, b, bh_u, bv_u, V); info["w"] = w; dt = block_para
        else:
            Gm, Mv, Mh, info = mdl.ordered(W, a, b, bh_u, bv_u, V[0], V[1]); dt = block_ord
        V = (info["V_h"], info["V_v"])
        hist.append(dict(step=t, w=w, e=info["e"], lam=lam, V_h=V[0], V_v=V[1], s=info.get("s"), a_rms=float(np.sqrt((a ** 2).mean())), b_rms=float(np.sqrt((b ** 2).mean()))))
        if log:
            log(hist[-1])
        if info["e"] >= e_stop:
            if prev is None:
                return dict(W=W, a=a, b=b, step=t, info=info, hist=hist)
            f = (e_stop - prev[4]["e"]) / (info["e"] - prev[4]["e"])
            return dict(W=prev[1] + f * (W - prev[1]), a=prev[2] + f * (a - prev[2]), b=prev[3] + f * (b - prev[3]), step=prev[0] + f * (t - prev[0]),
                        info=info, info_prev=prev[4], frac=f, hist=hist)
        prev = (t, W.copy(), a.copy(), b.copy(), info)
        c = 0.5 * rate * dt
        W = W + c * (Gd - Gm)
        if biases:
            a = a + c * (xd - Mv); b = b + c * (md - Mh)
        t += dt
    return dict(W=W, a=a, b=b, step=t, info=info, hist=hist, timeout=True)


# ---------------------------------------------------------------------------------------------------------------------
# the heat at the crossing
# ---------------------------------------------------------------------------------------------------------------------
def _closure(law, beta, mu, p, p_arg, c, V, dV):
    out = np.array([LG.unit(law, mu * pa + ci, Vi + dV * pi * pi) for pi, pa, ci, Vi in zip(p, p_arg, c, V)])
    return out[:, 0], out[:, 1], beta * out[:, 2]


def heat(law, W, a, b, beta_h, beta_v, e, s, dVv, dVh, iters=40, tol=1e-7):
    """the per-unit LG heat of (W, a, b) with per-unit unit-slope inverse temperatures when the top pair is ordered with time-mean overlaps
    m_v m_h = e, m_h / m_v = s (e = 0: the paramagnet), the slow-mode variances dV p_i^2 added to each unit's fast variance; returns Q and the
    trainer's linearized entropy production slin = -(L1/2) sum k <dE> (link gains k)."""
    nv, nh = W.shape
    U, sv, Vt = np.linalg.svd(W, full_matrices=False); Wb = W - sv[0] * np.outer(U[:, 0], Vt[0])
    pv, ph = U[:, 0] * math.sqrt(nv), Vt[0] * math.sqrt(nh)
    if pv.sum() < 0:
        pv, ph = -pv, -ph
    pva, pha = pv * beta_v / beta_v.mean(), ph * beta_h / beta_h.mean()
    cv, chh = beta_v * a, beta_h * b
    Vh, Vv = np.full(nh, 0.1), np.full(nv, 0.1)
    for _ in range(iters):
        if e > 0:
            mv_t, mh_t = math.sqrt(e / s), math.sqrt(e * s)
            gv = lambda mu: float(np.mean(pv * _closure(law, beta_v, mu, pv, pva, cv, Vv, dVv)[0])) - mv_t
            gh = lambda mu: float(np.mean(ph * _closure(law, beta_h, mu, ph, pha, chh, Vh, dVh)[0])) - mh_t
            lo = -5.0
            muv = brentq(gv, lo, 80.0) if gv(lo) < 0 else 0.0; muh = brentq(gh, lo, 80.0) if gh(lo) < 0 else 0.0
        else:
            muv = muh = 0.0
        Mv, n_v, bb_v = _closure(law, beta_v, muv, pv, pva, cv, Vv, dVv); Mh, n_h, bb_h = _closure(law, beta_h, muh, ph, pha, chh, Vh, dVh)
        hb = LGH.lg_hetero(Wb if e > 0 else W, bb_h, bb_v, n_h, n_v)
        Vh_new, Vv_new = beta_h ** 2 * hb["VFh"], beta_v ** 2 * hb["VFv"]
        dlt = max(np.abs(Vh_new - Vh).max(), np.abs(Vv_new - Vv).max())
        Vh, Vv = 0.5 * (Vh + Vh_new), 0.5 * (Vv + Vv_new)
        if dlt < tol:
            break
    full = LGH.lg_hetero(W, bb_h, bb_v, n_h, n_v)
    k_h = beta_h if law == "logistic" else beta_h / SQ2PI; k_v = beta_v if law == "logistic" else beta_v / SQ2PI
    L1 = 2.0 if law == "logistic" else 2.0 * SQ2PI
    slin = -(L1 / 2) * (float(k_h @ full["dEh"]) + float(k_v @ full["dEv"]))
    return dict(Q=full["Q"], slin=slin, q_v=float((Mv ** 2).mean()), q_h=float((Mh ** 2).mean()), V_h=float(Vh.mean()), V_v=float(Vv.mean()),
                n_v=float(n_v.mean()), n_h=float(n_h.mean()), mu_v=muv, mu_h=muh)
