"""Task e4-th-slope: the mean-field learning flow of the product rule  dW/dt = (rate / 2) [<x mu_h(x)^T>_data - <v mu_h(v)^T>_model]
(the PCD-1 rule of every machine class here, rkm_disorder.Run.update and its circuit twin; mu_h(x) = <h | x> the hidden layer's conditional mean,
exact for the data term because the data-phase hidden state is a sample of P(h | x)).
  data term   exact: the data matrix X (P, N_v) times the hidden conditional means at the current couplings (and the current per-unit gains)
  model term  the stationary model moment E_B[v h^T] of the PCD pair (the new visible sample with the hidden state it was drawn from): paramagnet,
              linear-Gaussian (Stein): B_v W C_h with C_h the LG hidden covariance
              (ts_lg); ordered phase handled by `model_moment` (mode part from the reduced chain, bulk part LG)
Gains: fixed (RBM classes) or the circuit's conductance normalization g_j = sqrt(beta N_v) / (sum_i |w_ij| + |b_j| + g_leak).
Biases a, b follow the same rule (da = rate/2 (<x> - <v>), db = rate/2 (<mu_h(x)> - <mu_h(v)>)); both stay near zero here (|a|, |b| < 0.013 sigma0-units)."""
import math
import numpy as np
from scipy import special
import ts_lg as LGH

SQ2PI = math.sqrt(2 / math.pi)


def resp(law, a):
    """<s | a> at the link argument a (logistic tanh a; probit erf(a / sqrt 2))."""
    return np.tanh(a) if law == "logistic" else special.erf(a / math.sqrt(2.0))


def unit_beta(law, k):
    return k if law == "logistic" else SQ2PI * k


class Machine:
    def __init__(self, law, k_h, k_v, circuit=None):
        self.law, self.k_h0, self.k_v0, self.circuit = law, np.asarray(k_h, float), np.asarray(k_v, float), circuit

    def gains(self, W, a, b):
        if self.circuit is None:
            return self.k_h0, self.k_v0
        beta, leak = self.circuit; nv, nh = W.shape
        return math.sqrt(beta * nv) / (np.abs(W).sum(0) + np.abs(b) + leak), math.sqrt(beta * nh) / (np.abs(W).sum(1) + np.abs(a) + leak)


def data_moment(mach, X, W, a, b):
    k_h, _ = mach.gains(W, a, b)
    mu = resp(mach.law, (X @ W + b) * k_h)
    return X.T @ mu / X.shape[0], X.mean(0), mu.mean(0)


def unit_slope_noise(law, V, n=60):
    z, w = np.polynomial.hermite_e.hermegauss(n); w = w / w.sum(); x = math.sqrt(max(V, 0)) * z
    f = np.tanh(x) if law == "logistic" else special.erf(math.sqrt(math.pi) * x / 2)
    fp = 1 - np.tanh(x) ** 2 if law == "logistic" else np.exp(-math.pi * x * x / 4)
    return float(w @ fp), float(1 - w @ f ** 2)


PAIRING = "B"     # "A" reproduces the wrong pairing (the control of report section 2): B_h C_v W


def model_moment_para(mach, W, a, b, V0=(0.1, 0.1), iters=60):
    """paramagnetic LG model moment E[v mu_h(v)^T] = B_h-weighted C_v W (per-unit gains allowed), with self-consistent layer field variances."""
    k_h, k_v = mach.gains(W, a, b); bh_u = unit_beta(mach.law, k_h); bv_u = unit_beta(mach.law, k_v)
    Vh, Vv = V0
    for _ in range(iters):
        slh, nh = unit_slope_noise(mach.law, Vh); slv, nv = unit_slope_noise(mach.law, Vv)
        r = LGH.lg_hetero(W, bh_u * slh, bv_u * slv, np.full(W.shape[1], nh), np.full(W.shape[0], nv))
        Vh_new = float((bh_u ** 2 * r["VFh"]).mean()); Vv_new = float((bv_u ** 2 * r["VFv"]).mean())
        done = abs(Vh_new - Vh) < 1e-9 and abs(Vv_new - Vv) < 1e-9
        Vh, Vv = 0.5 * (Vh + Vh_new), 0.5 * (Vv + Vv_new)
        if done:
            break
    # the PCD statistic pairs the NEW visible sample with the hidden state that produced it (rkm.ProbitRBM.gibbs returns (x', y), x' ~ P(v | y)):
    # the phase after the visible half-step, E_B[v h^T] = E[mu_v(h) h^T] = B_v W C_h (Stein), not B_h C_v W (they agree only at one temperature)
    G = (bv_u * slv)[:, None] * (W @ r["Ch"]) if PAIRING == "B" else (r["Cv"] @ W) * (bh_u * slh)[None, :]
    return G, dict(V_h=Vh, V_v=Vv, rho=r["rho"])


def flow_para(mach, X, W0, steps, rate, block=20, a0=None, b0=None, snaps=()):
    W = W0.copy(); a = np.zeros(W.shape[0]) if a0 is None else a0.copy(); b = np.zeros(W.shape[1]) if b0 is None else b0.copy()
    out = {}; t = 0; V = (0.1, 0.1)
    while t < steps:
        dt = min(block, steps - t)
        Gd, xd, md = data_moment(mach, X, W, a, b)
        Gm, info = model_moment_para(mach, W, a, b, V); V = (info["V_h"], info["V_v"])
        W = W + 0.5 * rate * dt * (Gd - Gm); a = a + 0.5 * rate * dt * xd; b = b + 0.5 * rate * dt * md   # model means are zero in the paramagnet
        t += dt
        if t in snaps:
            out[t] = (W.copy(), a.copy(), b.copy(), info)
    return W, a, b, out


# ---------------------------------------------------------------------------------------------------------------------
# through the transition: the ordering mode from the reduced chain, the bulk from the per-unit LG
# ---------------------------------------------------------------------------------------------------------------------
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import pred_theory as _T  # noqa: E402


def smoothed(law, V, lim=12.0, n=4001):
    """tables of f_V(x) = E f(x + sqrt(V) z), its noise 1 - E f^2 and slope E f' on a grid of the unit-slope argument x."""
    x = np.linspace(-lim, lim, n); z, w = np.polynomial.hermite_e.hermegauss(40); w = w / w.sum()
    y = x[:, None] + math.sqrt(max(V, 0)) * z[None]
    f = np.tanh(y) if law == "logistic" else special.erf(math.sqrt(math.pi) * y / 2)
    fp = 1 - np.tanh(y) ** 2 if law == "logistic" else np.exp(-math.pi * y * y / 4)
    return x, f @ w, 1 - (f ** 2) @ w, fp @ w


class Ordered:
    """the model moment and the chain readings at couplings W whose top pair is the ordering mode."""

    def __init__(self, law, X, xi, n_chains=256, n_sweeps=300, burn=75, seed=0, var="marg"):
        self.law, self.X, self.xi, self.B, self.T, self.burn, self.var = law, X, xi, n_chains, n_sweeps, burn, var
        self.rng = np.random.default_rng(seed)

    def __call__(self, W, beta_h, beta_v, V_h, V_v, reps=1):
        law = self.law; nv, nh = W.shape
        U, s, Vt = np.linalg.svd(W, full_matrices=False)
        sg = 1.0 if U[:, 0] @ self.xi >= 0 else -1.0
        u1, v1, lam = U[:, 0] * sg, Vt[0] * sg, s[0]
        p, eta = u1 * math.sqrt(nv), v1 * math.sqrt(nh)
        bh, bv = float(np.mean(beta_h)), float(np.mean(beta_v)); tau = bh / bv
        w = math.sqrt(bh * bv) * lam
        pc = _T.PatternChain(law, nv, nh, tau, V_h, V_v, p, eta, var=self.var)
        m0 = np.concatenate([self.rng.choice(self.X @ p / nv, self.B, replace=True) for _ in range(reps)])
        XV, XH = pc.run(w, m0, self.T, self.burn, rng=self.rng)
        Kh, Kv = w * math.sqrt(tau * nv / nh), w * math.sqrt(nh / (tau * nv))
        # readings (the training rows' protocol): per-chain time means after burn
        xv, xh = XV[self.burn:], XH[self.burn:]
        e = float((xv.mean(0) * xh.mean(0)).mean())
        mv_abs, mh_abs = float(np.abs(xv.mean(0)).mean()), float(np.abs(xh.mean(0)).mean())
        var_v, var_h = float(xv.var(0).mean()), float(xh.var(0).mean())              # within-chain variances of the overlaps
        # the PCD pair (v', h): h drawn from v (overlap XV[t-1]), v' from h (overlap XH[t] -> XV[t])
        mvp = XV[self.burn - 1:-1].ravel(); mhs = XH[self.burn:].ravel()
        sel = self.rng.choice(mvp.size, min(4000, mvp.size), replace=False); mvp, mhs = mvp[sel], mhs[sel]
        xh_t, fh, nh_t, sh_t = smoothed(law, V_h); xv_t, fv, nv_t, sv_t = smoothed(law, V_v)
        A_arg = Kv * np.outer(mhs, p); B_arg = Kh * np.outer(mvp, eta)                 # (S, N_v), (S, N_h) unit-slope mean arguments
        A = np.interp(A_arg, xv_t, fv); Bm = np.interp(B_arg, xh_t, fh)
        G_mean = A.T @ Bm / A.shape[0]                                                    # E[mu_v(h) mu_h(v)^T] over the mode's fluctuations
        n_v = np.interp(A_arg, xv_t, nv_t).mean(0); sl_v = np.interp(A_arg, xv_t, sv_t).mean(0)
        n_h = np.interp(B_arg, xh_t, nh_t).mean(0); sl_h = np.interp(B_arg, xh_t, sh_t).mean(0)
        bb_v, bb_h = beta_v * sl_v, beta_h * sl_h
        Wm = lam * np.outer(u1, v1); Wb = W - Wm
        r = LGH.lg_hetero(Wb, bb_h, bb_v, n_h, n_v)
        G = G_mean + (bb_v[:, None] * Wm) * n_h[None, :] + bb_v[:, None] * (Wb @ r["Ch"])
        Vh_new = float((beta_h ** 2 * r["VFh"]).mean()); Vv_new = float((beta_v ** 2 * r["VFv"]).mean())
        return G, dict(w=w, lam=lam, e=e, m_v=mv_abs, m_h=mh_abs, s=mh_abs / max(mv_abs, 1e-12), var_v=var_v, var_h=var_h, Kv=Kv, Kh=Kh,
                       V_h=Vh_new, V_v=Vv_new, n_v=float(n_v.mean()), n_h=float(n_h.mean()), u1=u1, v1=v1, nv_u=n_v, nh_u=n_h, bbv_u=bb_v, bbh_u=bb_h, kurt_v=float((p ** 4).mean()), kurt_h=float((eta ** 4).mean()))


def flow(mach, X, xi, W0, rate, e_stop=0.2, w_lo=0.8, block_para=20, block_ord=10, max_steps=9000, log=None, seed=0, snap_steps=()):
    """integrate the mean-field learning flow from W0 until the chain's time-mean ordered energy reaches e_stop; returns the couplings at
    the crossing (linear interpolation between the bracketing flow steps), the step, and the chain readings there."""
    W = W0.copy(); nv, nh = W.shape; a = np.zeros(nv); b = np.zeros(nh)
    ordc = Ordered(mach.law, X, xi, seed=seed)
    t = 0; V = (0.1, 0.1); prev = None; hist = []; snaps = {}
    while t < max_steps:
        k_h, k_v = mach.gains(W, a, b); bh_u, bv_u = unit_beta(mach.law, k_h), unit_beta(mach.law, k_v)
        lam = np.linalg.svd(W, compute_uv=False)[0]; w = math.sqrt(float(bh_u.mean() * bv_u.mean())) * lam
        Gd, _, _ = data_moment(mach, X, W, a, b)
        if w < w_lo:
            Gm, info = model_moment_para(mach, W, a, b, V); V = (info["V_h"], info["V_v"]); info.update(w=w, e=0.0); dt = block_para
        else:
            Gm, info = ordc(W, bh_u, bv_u, V[0], V[1]); V = (info["V_h"], info["V_v"]); dt = block_ord
        hist.append(dict(step=t, w=w, e=info["e"], lam=lam, V_h=V[0], V_v=V[1], s=info.get("s")))
        if log:
            log(f"step {t} w {w:.4f} e {info['e']:.4f} V {V[0]:.4f} {V[1]:.4f}")
        if t in snap_steps:
            snaps[t] = W.copy()
        if info["e"] >= e_stop:
            if prev is None:
                return dict(W=W, step=t, info=info, hist=hist, snaps=snaps)
            f = (e_stop - prev[2]["e"]) / (info["e"] - prev[2]["e"])
            Wx = prev[1] + f * (W - prev[1])
            return dict(W=Wx, step=prev[0] + f * (t - prev[0]), info=info, info_prev=prev[2], frac=f, hist=hist, snaps=snaps)
        prev = (t, W.copy(), info)
        W = W + 0.5 * rate * dt * (Gd - Gm)
        t += dt
    return dict(W=W, step=t, info=info, hist=hist, snaps=snaps, timeout=True)


def adiabatic_heat(mach, X, xi, W, seed=0, n_chains=1024, V0=(0.1, 0.1), iters=6):
    """the heat at couplings W with the ordering mode treated adiabatically: each unit's noise and slope averaged over the reduced chain's samples
    of the mode amplitude (the training rows' protocol: chains from data rows, 300 sweeps, 75 discarded), the bulk field variances
    self-consistent (per-unit LG on the bulk), the conduction by the per-unit LG on the full W (the mode's own channel included).
    Returns Q, slin and the chain readings."""
    law = mach.law; nv, nh = W.shape
    k_h, k_v = mach.gains(W, np.zeros(nv), np.zeros(nh)); bh_u, bv_u = unit_beta(law, k_h), unit_beta(law, k_v)
    ordc = Ordered(law, X, xi, n_chains=n_chains, seed=seed)
    V = V0
    for _ in range(iters):
        _, info = ordc(W, bh_u, bv_u, V[0], V[1])
        Vn = (info["V_h"], info["V_v"])
        if abs(Vn[0] - V[0]) < 1e-5 and abs(Vn[1] - V[1]) < 1e-5:
            V = Vn; break
        V = Vn
    full = LGH.lg_hetero(W, info["bbh_u"], info["bbv_u"], info["nh_u"], info["nv_u"])
    L1 = 2.0 if law == "logistic" else 2.0 * SQ2PI
    slin = -(L1 / 2) * (float(k_h @ full["dEh"]) + float(k_v @ full["dEv"]))
    return dict(Q=full["Q"], slin=slin, e=info["e"], s=info["s"], V_h=V[0], V_v=V[1], w=info["w"])
