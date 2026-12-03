"""Copied unchanged in content from e4-heat-theory/code/theory_lg.py (task e4-heat-theory, report section 7.1).

Closed linear-Gaussian (LG) theory of the heat of a two-temperature bipartite chain (task e4-heat-theory).

Unit-slope response f (logistic tanh, probit erf(sqrt(pi) x / 2)), linear inverse temperatures beta_h, beta_v, couplings with bulk singular
values lam_k. Per unit: x ~ N(mu, V) (unit-slope field), M = E f, n = 1 - E f^2 (sampling noise), sl = E f' (mean slope), b = beta sl.
Mode k of the bulk: m_h' = b_h lam_k m_v + noise(n_h), m_v' = b_v lam_k m_h' + noise(n_v); g_k = b_h b_v lam_k^2;
X_v,k = (n_v + b_v^2 lam_k^2 n_h) / (1 - g_k^2), X_h,k = (n_h + b_h^2 lam_k^2 n_v) / (1 - g_k^2).
Heat per sweep (absorbed from the hidden bath):  Q = (b_v n_h - b_h n_v) sum_k lam_k^2 / (1 + g_k).
Field variances (self-consistent): V_h = beta_h^2 sum_k lam_k^2 X_v,k / N_h, V_v = beta_v^2 sum_k lam_k^2 X_h,k / N_v.
Ordered state: frozen fractions q_v, q_h enter through the unit means mu (M^2 = q for a uniform mode; for a Gaussian mode mu_i = mu z_i)."""
import math
import numpy as np
from scipy.optimize import brentq

Z, WZ = np.polynomial.hermite_e.hermegauss(60); WZ = WZ / WZ.sum()


def f(law, x):
    return np.tanh(x) if law == "logistic" else np.vectorize(math.erf)(math.sqrt(math.pi) * x / 2)


def fp(law, x):
    return 1 - np.tanh(x) ** 2 if law == "logistic" else np.exp(-math.pi * x * x / 4)


def unit(law, mu, V):
    x = mu + math.sqrt(max(V, 0)) * Z
    fx = f(law, x)
    return float(WZ @ fx), float(1 - WZ @ fx ** 2), float(WZ @ fp(law, x))


def layer(law, mu, V, kind):
    """layer averages (q, n, sl) for a mode of the given shape with mean-field amplitude mu."""
    if kind == "uniform" or mu == 0:
        M, n, sl = unit(law, mu, V); return M * M, n, sl
    vals = [unit(law, mu * z, V) for z in Z]
    M = np.array([v[0] for v in vals]); n = np.array([v[1] for v in vals]); sl = np.array([v[2] for v in vals])
    return float(WZ @ M ** 2), float(WZ @ n), float(WZ @ sl)


def mu_for_q(law, q, V, kind):
    if q <= 0:
        return 0.0
    return brentq(lambda m: layer(law, m, V, kind)[0] - q, 0.0, 60.0)


def heat(law, bh, bv, lam2, nv, nh, q_v=0.0, q_h=0.0, kind="uniform", iters=60, V0=None):
    lam2 = np.asarray(lam2, float)
    Vh, Vv = (bh ** 2 * lam2.sum() / nh, bv ** 2 * lam2.sum() / nv) if V0 is None else V0
    for _ in range(iters):
        mh = mu_for_q(law, q_h, Vh, kind); mv = mu_for_q(law, q_v, Vv, kind)
        _, n_h, sl_h = layer(law, mh, Vh, kind); _, n_v, sl_v = layer(law, mv, Vv, kind)
        b_h, b_v = bh * sl_h, bv * sl_v
        g = b_h * b_v * lam2
        Xv = (n_v + b_v ** 2 * lam2 * n_h) / (1 - g ** 2); Xh = (n_h + b_h ** 2 * lam2 * n_v) / (1 - g ** 2)
        Vh_new = bh ** 2 * float((lam2 * Xv).sum()) / nh; Vv_new = bv ** 2 * float((lam2 * Xh).sum()) / nv
        if abs(Vh_new - Vh) < 1e-10 and abs(Vv_new - Vv) < 1e-10:
            Vh, Vv = Vh_new, Vv_new; break
        Vh, Vv = 0.5 * (Vh + Vh_new), 0.5 * (Vv + Vv_new)
    S = float((lam2 / (1 + g)).sum())
    w = lam2 / (1 + g); G = float((w * g / (1 + g)).sum() / w.sum())
    return dict(Q=(b_v * n_h - b_h * n_v) * S, V_h=Vh, V_v=Vv, n_h=n_h, n_v=n_v, sl_h=sl_h, sl_v=sl_v, G=G,
                beta_eff_h=b_h / n_h, beta_eff_v=b_v / n_v, sigma_lin=(bv - bh) * (b_v * n_h - b_h * n_v) * S)


def coefficients(law, bh, bv, lam2, nv, nh, kind="uniform", dq=1e-3):
    """first-order coefficients c_v, c_h of Q/Q0 = 1 - c_v q_v - c_h q_h (numerical derivative of the closed theory at q = 0)."""
    Q0 = heat(law, bh, bv, lam2, nv, nh, kind=kind)
    Qv = heat(law, bh, bv, lam2, nv, nh, q_v=dq, kind=kind, V0=(Q0["V_h"], Q0["V_v"]))
    Qh = heat(law, bh, bv, lam2, nv, nh, q_h=dq, kind=kind, V0=(Q0["V_h"], Q0["V_v"]))
    return (1 - Qv["Q"] / Q0["Q"]) / dq, (1 - Qh["Q"] / Q0["Q"]) / dq, Q0


def layer_m(law, mu, V, kind):
    """(q, m, n, sl) with m = the overlap per spin along the mode (uniform: M; Gaussian mode: E[z M(mu z)])."""
    if kind == "uniform" or mu == 0:
        M, n, sl = unit(law, mu, V); return M * M, abs(M), n, sl
    vals = [unit(law, mu * z, V) for z in Z]
    M = np.array([v[0] for v in vals]); n = np.array([v[1] for v in vals]); sl = np.array([v[2] for v in vals])
    return float(WZ @ M ** 2), float(WZ @ (Z * M)), float(WZ @ n), float(WZ @ sl)


def heat_at_e(law, bh, bv, lam2, nv, nh, e, s, kind="gauss"):
    """closed-theory heat when the ordered mode has m_v m_h = e and m_h / m_v = s (field variances from the paramagnet, then iterated)."""
    p0 = heat(law, bh, bv, lam2, nv, nh, kind=kind)
    mv_t = math.sqrt(e / s); mh_t = math.sqrt(e * s)
    Vh, Vv = p0["V_h"], p0["V_v"]
    for _ in range(8):
        muv = brentq(lambda m: layer_m(law, m, Vv, kind)[1] - mv_t, 0.0, 60.0); muh = brentq(lambda m: layer_m(law, m, Vh, kind)[1] - mh_t, 0.0, 60.0)
        qv = layer_m(law, muv, Vv, kind)[0]; qh = layer_m(law, muh, Vh, kind)[0]
        t = heat(law, bh, bv, lam2, nv, nh, q_v=qv, q_h=qh, kind=kind, V0=(Vh, Vv))
        if abs(t["V_h"] - Vh) < 1e-6 and abs(t["V_v"] - Vv) < 1e-6:
            break
        Vh, Vv = t["V_h"], t["V_v"]
    return t["Q"] / p0["Q"], qv, qh, p0, t
