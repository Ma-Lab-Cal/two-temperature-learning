"""Task e4-th-slope: the learning flow and the heat with several slow modes (version 3; ts_flow2 is the one-mode version).

Every top pair of W whose w_eff = sqrt(<beta_h><beta_v>) lambda_k reaches w_on (0.85) is a slow mode: its overlaps m_v,k = p_k . v / N_v and
m_h,k = eta_k . h / N_h (unit patterns p_k = sqrt(N_v) u_k, eta_k = sqrt(N_h) v_k) are carried by a K-coordinate chain whose half-steps are
Gaussian with the exact conditional means and covariances summed over the units (the CLT of the mf-class chain, K-dimensional):
    hidden step: x_j = sum_k Kh_{k,j} eta_{k,j} m_v,k + beta_h,j b_j,  mu_j = f_V(x_j),
                 m_h,k = (1/N_h) sum_j eta_{k,j} mu_j + noise,  Cov = (1/N_h^2) sum_j eta_{k,j} eta_{l,j} (1 - mu_j^2)
with Kh_{k,j} = beta_h,j lambda_k sqrt(N_v / N_h) (per-unit gains allowed), likewise the visible step. The rest of W (the bulk) is linear-Gaussian
per unit. With one slow mode this is version 2's chain. The heat at the reading is the per-unit LG conduction on the full W with each
unit's noise and slope averaged over the chain's samples (the adiabatic closure: the bulk relaxes in a sweep, the slow modes in many)."""
import math
import numpy as np
import ts_lg as LGH
from ts_flow import Machine, unit_beta, data_moment, smoothed, SQ2PI  # noqa: F401
from ts_flow2 import Model as _M2

W_ON = 0.85
K_MAX = 3


def slow_pairs(W, xi, bh, bv, w_on=W_ON, kmax=K_MAX):
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    w = math.sqrt(bh * bv) * s
    k = int(max(1, min(kmax, (w >= w_on).sum())))
    U, s, Vt = U[:, :k].copy(), s[:k].copy(), Vt[:k].copy()
    for i in range(k):
        ref = xi if i == 0 else np.ones(W.shape[0])
        if U[:, i] @ ref < 0:
            U[:, i] *= -1; Vt[i] *= -1
    return U, s, Vt


class KChain:
    def __init__(self, law, P, E, Kv, Kh, c_v, c_h, V_v, V_h):
        """P (K, N_v), E (K, N_h) unit patterns; Kv (K, N_v), Kh (K, N_h) per-unit mode gains; c offsets; V fast variances."""
        self.P, self.E, self.Kv, self.Kh, self.c_v, self.c_h = P, E, Kv, Kh, c_v, c_h
        self.tv = smoothed(law, V_v); self.th = smoothed(law, V_h)

    def _half(self, m_in, Kout, Pout, c_out, tab, rng):
        x, f = tab[0], tab[1]
        arg = (m_in @ (Kout * Pout)) + c_out[None]                     # (B, N_out)
        mu = np.interp(arg, x, f)
        N = Pout.shape[1]
        mean = mu @ Pout.T / N                                          # (B, K)
        w = 1 - mu ** 2
        cov = np.einsum("bj,kj,lj->bkl", w, Pout, Pout) / N ** 2          # (B, K, K)
        L = np.linalg.cholesky(cov + 1e-14 * np.eye(cov.shape[1])[None])
        z = rng.standard_normal(mean.shape)
        return np.clip(mean + np.einsum("bkl,bl->bk", L, z), -1, 1), arg

    def run(self, mv0, n_sweeps, rng):
        mv = mv0.copy(); B, K = mv.shape
        XV = np.empty((n_sweeps + 1, B, K)); XH = np.empty((n_sweeps, B, K)); XV[0] = mv
        for t in range(n_sweeps):
            mh, _ = self._half(mv, self.Kh, self.E, self.c_h, self.th, rng)
            mv, _ = self._half(mh, self.Kv, self.P, self.c_v, self.tv, rng)
            XH[t] = mh; XV[t + 1] = mv
        return XV, XH


class Model(_M2):
    """version 3 model moments: K slow modes from KChain, the bulk LG; para() inherited from version 2."""

    def ordered(self, W, a, b, beta_h, beta_v, V_h, V_v, return_units=False):
        law = self.law; nv, nh = W.shape
        bh, bv = float(np.mean(beta_h)), float(np.mean(beta_v))
        U, s, Vt = slow_pairs(W, self.xi, bh, bv); K = s.size
        P, E = (U * math.sqrt(nv)).T, Vt * math.sqrt(nh)
        Kh = beta_h[None] * s[:, None] * math.sqrt(nv / nh); Kv = beta_v[None] * s[:, None] * math.sqrt(nh / nv)
        ch = KChain(law, P, E, Kv, Kh, beta_v * a, beta_h * b, V_v, V_h)
        m0 = self.X[self.rng.choice(self.X.shape[0], self.B, replace=True)] @ P.T / nv
        XV, XH = ch.run(m0, self.T, self.rng)
        xv_r, xh_r = XV[1 + self.burn:], XH[self.burn:]
        ek = (xv_r.mean(0) * xh_r.mean(0)).mean(0)                         # (K,) per pair, sign-aware
        e = float(ek.sum())
        mv_abs, mh_abs = float(np.abs(xv_r[..., 0].mean(0)).mean()), float(np.abs(xh_r[..., 0].mean(0)).mean())
        mvp = XV[self.burn:-1].reshape(-1, K); mhs = XH[self.burn:].reshape(-1, K)
        sel = self.rng.choice(mvp.shape[0], min(self.nm, mvp.shape[0]), replace=False); mvp, mhs = mvp[sel], mhs[sel]
        xv, fv, nvt, svt = ch.tv; xh, fh, nht, sht = ch.th
        A_arg = mhs @ (Kv * P) + (beta_v * a)[None]; B_arg = mvp @ (Kh * E) + (beta_h * b)[None]
        A = np.interp(A_arg, xv, fv); Bm = np.interp(B_arg, xh, fh)
        G_mean = A.T @ Bm / A.shape[0]
        Mv, Mh = A.mean(0), Bm.mean(0)
        n_v = np.interp(A_arg, xv, nvt).mean(0); bb_v = beta_v * np.interp(A_arg, xv, svt).mean(0)
        n_h = np.interp(B_arg, xh, nht).mean(0); bb_h = beta_h * np.interp(B_arg, xh, sht).mean(0)
        Wm = (U * s[None]) @ Vt; Wb = W - Wm
        r = LGH.lg_hetero(Wb, bb_h, bb_v, n_h, n_v)
        G = G_mean + (bb_v[:, None] * Wm) * n_h[None, :] + bb_v[:, None] * (Wb @ r["Ch"])
        info = dict(w=math.sqrt(bh * bv) * s[0], w_k=(math.sqrt(bh * bv) * s).tolist(), K=K, e=e, e_k=ek.tolist(), m_v=mv_abs, m_h=mh_abs,
                    s=mh_abs / max(mv_abs, 1e-12), V_h=float((beta_h ** 2 * r["VFh"]).mean()), V_v=float((beta_v ** 2 * r["VFv"]).mean()),
                    rho_bulk=r["rho"], a_rms=float(np.sqrt((a ** 2).mean())), b_rms=float(np.sqrt((b ** 2).mean())))
        if return_units:
            info.update(n_v_u=n_v, n_h_u=n_h, bb_v_u=bb_v, bb_h_u=bb_h)
        return G, Mv, Mh, info


def flow(mach, X, xi, W0, rate, e_stop=0.2, w_lo=0.8, block_para=20, block_ord=10, max_steps=9000, log=None, seed=0):
    W = W0.copy(); nv, nh = W.shape; a = np.zeros(nv); b = np.zeros(nh)
    mdl = Model(mach.law, X, xi, seed=seed)
    t = 0; V = (0.1, 0.1); prev = None; hist = []
    while t < max_steps:
        k_h, k_v = mach.gains(W, a, b); bh_u, bv_u = unit_beta(mach.law, k_h), unit_beta(mach.law, k_v)
        lam = np.linalg.svd(W, compute_uv=False)[0]; w = math.sqrt(float(bh_u.mean() * bv_u.mean())) * lam
        Gd, xd, md = data_moment(mach, X, W, a, b)
        if w < w_lo:
            Gm, Mv, Mh, info = mdl.para(W, a, b, bh_u, bv_u, V); info["w"] = w; info["K"] = 0; dt = block_para
        else:
            Gm, Mv, Mh, info = mdl.ordered(W, a, b, bh_u, bv_u, V[0], V[1]); dt = block_ord
        V = (info["V_h"], info["V_v"])
        hist.append(dict(step=t, w=w, e=info["e"], K=info.get("K"), V_h=V[0], V_v=V[1], s=info.get("s"), w_k=info.get("w_k")))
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
        W = W + c * (Gd - Gm); a = a + c * (xd - Mv); b = b + c * (md - Mh)
        t += dt
    return dict(W=W, a=a, b=b, step=t, info=info, hist=hist, timeout=True)


def heat_adiabatic(mach, X, xi, W, a, b, seed=0, n_chains=1024, iters=6):
    """the heat and slin at (W, a, b): per-unit LG on the full W with each unit's noise and slope averaged over the K-mode chain's samples,
    the bulk fast variances self-consistent. Returns Q, slin and the chain's readings (e, s)."""
    law = mach.law; nv, nh = W.shape
    k_h, k_v = mach.gains(W, a, b); bh_u, bv_u = unit_beta(law, k_h), unit_beta(law, k_v)
    mdl = Model(law, X, xi, n_chains=n_chains, seed=seed, n_moment=8000)
    V = (0.1, 0.1)
    for _ in range(iters):
        _, _, _, info = mdl.ordered(W, a, b, bh_u, bv_u, V[0], V[1], return_units=True)
        Vn = (info["V_h"], info["V_v"]); done = abs(Vn[0] - V[0]) < 1e-5 and abs(Vn[1] - V[1]) < 1e-5; V = Vn
        if done:
            break
    full = LGH.lg_hetero(W, info["bb_h_u"], info["bb_v_u"], info["n_h_u"], info["n_v_u"])
    L1 = 2.0 if law == "logistic" else 2.0 * SQ2PI
    slin = -(L1 / 2) * (float(k_h @ full["dEh"]) + float(k_v @ full["dEv"]))
    return dict(Q=full["Q"], slin=slin, e=info["e"], e_k=info["e_k"], s=info["s"], K=info["K"], w_k=info["w_k"])


def heat0(mach, W0):
    import ts_flow2 as F2
    law = mach.law; nv, nh = W0.shape; z = np.zeros(nv), np.zeros(nh)
    k_h, k_v = mach.gains(W0, *z); return F2.heat(law, W0, z[0], z[1], unit_beta(law, k_h), unit_beta(law, k_v), 0.0, 1.0, 0.0, 0.0)
