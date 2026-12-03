"""Task e4-held-out-predict: the prediction engine. Inputs: the noise law, the layer sizes, the two noise levels (beta_h, beta_v of the general
two-temperature machine, i.e. the unit-slope bulk field variances V_h = beta_h, V_v = beta_v), the initial couplings W0 (their singular values) and
the data (the visible pattern and the chains' start states). Nothing is read from any training run.

(1) The first transition: the one-slow-coordinate chain of e4-mf-class (code/rc.py, T1, T3, T6) for a rank-one mode with the annealed bulk,
    generalized from flat (+-1) patterns to the patterns the first feature actually has: the visible pattern xi = the top eigenvector of <x x^T>
    (pred_data.visible_pattern), the hidden pattern eta Gaussian (the quantiles of N(0, 1); the hidden singular vector grows along W0^T u).
    Given m_v = xi.v / N_v, the hidden overlap m_h = eta.h / N_h is Gaussian with the exact conditional mean (1/N_h) sum_j eta_j mu_h(K_h eta_j m_v)
    and variance (1/N_h^2) sum_j eta_j^2 q_h(K_h eta_j m_v) (the CLT over the units, error O(1/N) from the higher cumulants, as rc.TO), and likewise
    for the visible half-step; mu_l(x) = E f(x + d_l z) and q_l(x) = 1 - E f(x + d_l z)^2 with d_l^2 = V_l (rc.response, mf-class convention 'cond').
    K_h = w sqrt(tau / r), K_v = w sqrt(r / tau) with w the bare w_eff along the mode (w^2 = K_h K_v, K_h / K_v = tau / r).
    The measurement protocol of the training rows is reproduced: 128 chains started from data rows, 300 sweeps, 75 discarded; the connected
    within-well chi = var(x) - (mean_c |mean_t x|)^2 with x = sqrt(N_l) m_l; the ordered energy e = mean_c(mbar_v mbar_h); on a grid of w (the
    training checkpoints), smooth3 and the first local maximum above half the top (the part3 reader), averaged over repetitions.
    Here chi is the rows' chiabs: <x^2> - <|x|>^2 over all recorded samples (experiments/e4_rkm_bachtis.Run._moments, read as N_l chiabs_u1).
(2) The heat: the closed linear-Gaussian theory of e4-heat-theory (code/theory_lg.py): Q0 and sigma0 from the singular values of W0, the kink
    coupling w_c = (sbar_h sbar_v)^(-1/2) with the self-consistent field variances, and the heat-law secant k_e at e = 0.2 from heat_at_e with the
    slaving ratio s = m_h / m_v taken from (1) at e = 0.2 and the mode shapes of (1) (visible: the data pattern; hidden: Gaussian).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from scipy import special
from scipy.optimize import brentq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import theory_lg as LG  # noqa: E402  (copied unchanged from e4-heat-theory/code/theory_lg.py)

SQPI2 = math.sqrt(math.pi) / 2
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(40); GH_W = GH_W / GH_W.sum()


def f_law(law, x):
    return np.tanh(x) if law == "logistic" else special.erf(SQPI2 * x)


def fprime(law, x):
    return 1 - np.tanh(x) ** 2 if law == "logistic" else np.exp(-math.pi * x * x / 4)


def mu_q(law, x, d, var="cond"):
    """mean response E f(x + d z) and per-unit variance (cond: 1 - E f^2; marg: 1 - (E f)^2) on an array x."""
    y = f_law(law, x[..., None] + d * GH_X)
    mu = y @ GH_W
    q = 1 - (y ** 2) @ GH_W if var == "cond" else 1 - mu ** 2
    return mu, q


def group(p, n_bins=240):
    """a pattern as (values, weights): equal-count quantile bins of |p| with the bin means (sign gauged away), weights summing to 1."""
    a = np.sort(np.abs(p)); n = a.size
    if n <= n_bins:
        return a, np.full(n, 1.0 / n)
    edges = np.linspace(0, n, n_bins + 1).astype(int)
    vals = np.array([a[edges[i]:edges[i + 1]].mean() for i in range(n_bins)]); wts = np.diff(edges) / n
    return vals, wts


class PatternChain:
    def __init__(self, law, n_v, n_h, tau, V_h, V_v, xi, eta, var="cond", m_grid=np.linspace(-1.05, 1.05, 841)):
        self.law, self.n_v, self.n_h, self.tau, self.r = law, n_v, n_h, tau, n_h / n_v
        self.d_h, self.d_v = math.sqrt(V_h), math.sqrt(V_v)
        self.pv, self.wv = group(xi); self.ph, self.wh = group(eta)
        # second moments of the grouped patterns (1 for the raw patterns; the binning loses a little)
        self.var = var; self.mg = m_grid

    def tables(self, K, p, w, d, N):
        x = K * p[None, :] * self.mg[:, None]                  # (M, G)
        mu, q = mu_q(self.law, x, d, self.var)
        M = (mu * p[None]) @ w; S2 = ((q * p[None] ** 2) @ w) / N
        return M, np.sqrt(np.maximum(S2, 0))

    def run(self, w, m_v0, n_sweeps=300, burn=75, rng=None):
        """m_v0 (B,) start overlaps; returns (x_v, x_h) of shape (T, B) in the training rows' units (u . v, v1 . h)."""
        Kh = w * math.sqrt(self.tau / self.r); Kv = w * math.sqrt(self.r / self.tau)
        Mh, Sh = self.tables(Kh, self.ph, self.wh, self.d_h, self.n_h)
        Mv, Sv = self.tables(Kv, self.pv, self.wv, self.d_v, self.n_v)
        mv = np.asarray(m_v0, float).copy(); B = mv.size
        XV = np.empty((n_sweeps, B)); XH = np.empty((n_sweeps, B))
        mg = self.mg
        for t in range(n_sweeps):
            mh = np.interp(mv, mg, Mh) + np.interp(mv, mg, Sh) * rng.standard_normal(B)
            mv = np.interp(mh, mg, Mv) + np.interp(mh, mg, Sv) * rng.standard_normal(B)
            mh = np.clip(mh, -1, 1); mv = np.clip(mv, -1, 1)
            XV[t] = mv; XH[t] = mh
        return XV, XH

    def measure(self, w, m_v0, n_chains=128, n_sweeps=300, burn=75, reps=1, rng=None):
        """the training rows' readings at coupling w; reps independent 128-chain measurements stacked (shape (reps,) per reading)."""
        B = n_chains * reps
        XV, XH = self.run(w, m_v0, n_sweeps, burn, rng)
        XV = XV[burn:].reshape(-1, reps, n_chains); XH = XH[burn:].reshape(-1, reps, n_chains)
        out = {}
        for name, X, N in (("v", XV, self.n_v), ("h", XH, self.n_h)):
            x = X * math.sqrt(N)
            mt = x.mean(0)                                         # (reps, chains) the chain time means
            out[f"chi_{name}"] = (x ** 2).mean((0, 2)) - (np.abs(x).mean((0, 2))) ** 2        # the rows' chiabs (per-sample |x|; B.Run._moments)
            out[f"chitm_{name}"] = (x ** 2).mean((0, 2)) - (np.abs(mt).mean(1)) ** 2          # the per-chain time-mean form (chiabs_p columns)
            out[f"chifull_{name}"] = x.var(axis=(0, 2))
            out[f"mabs_{name}"] = np.abs(X.mean(0)).mean(1)
        out["e"] = (XV.mean(0) * XH.mean(0)).mean(1)
        return out


def smooth3(y):
    y = np.asarray(y, float); out = y.copy(); out[1:-1] = (y[:-2] + y[1:-1] + y[2:]) / 3.0; return out


def first_peak(y):
    y = smooth3(y); top = np.nanmax(y)
    for i in range(1, y.size - 1):
        if y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] >= 0.5 * top:
            return i
    return int(np.nanargmax(y))


def transition(law, n_v, n_h, tau, V_h, V_v, xi, eta, start_rows, w_grid, reps=16, seed=0, var="cond", reader="dense"):
    """The first-transition predictions on the w grid (the training checkpoints), per repetition read by the declared reader, then the means
    and spreads over repetitions; the mean curves; the slaving ratio s and w where the mean e first reaches 0.2.
    reader 'dense' (the dense protocol's reader, experiments/e4_fss_mnist28.layer_reading): each layer's raw maximum of the connected chi over
    the window, their ratio, w at the visible maximum. reader 'grid' (the general-2t reader, part3 running_example.py): smooth3, the first local
    maximum above half the top of the visible chi, the hidden chi at the same checkpoint."""
    pc = PatternChain(law, n_v, n_h, tau, V_h, V_v, xi, eta, var=var)
    rng = np.random.default_rng(seed)
    curves = {k: [] for k in ("chi_v", "chi_h", "e", "mabs_v", "mabs_h", "chifull_v", "chifull_h", "chitm_v", "chitm_h")}
    for w in w_grid:
        m0 = np.concatenate([rng.choice(start_rows, 128, replace=True) for _ in range(reps)])
        o = pc.measure(w, m0, reps=reps, rng=rng)
        for k in curves:
            curves[k].append(o[k])
    C = {k: np.array(v) for k, v in curves.items()}            # (W, reps)
    pk = []
    for j in range(reps):
        if reader == "grid":
            i = first_peak(C["chi_v"][:, j]); ih = i
        else:
            i = int(np.argmax(C["chi_v"][:, j])); ih = int(np.argmax(C["chi_h"][:, j]))
        pk.append((C["chi_v"][i, j], C["chi_h"][ih, j], w_grid[i], C["chi_h"][ih, j] / C["chi_v"][i, j]))
    pk = np.array(pk)
    mean = {k: C[k].mean(1) for k in C}
    i2 = int(np.argmax(mean["e"] >= 0.2)) if (mean["e"] >= 0.2).any() else None
    res = dict(chi_v=float(pk[:, 0].mean()), chi_h=float(pk[:, 1].mean()), w_peak=float(pk[:, 2].mean()), ratio=float(pk[:, 3].mean()),
               chi_v_sd=float(pk[:, 0].std(ddof=1)), chi_h_sd=float(pk[:, 1].std(ddof=1)), ratio_sd=float(pk[:, 3].std(ddof=1)), w_peak_sd=float(pk[:, 2].std(ddof=1)),
               chi_v_meancurve_max=float(mean["chi_v"].max()), chi_h_meancurve_max=float(mean["chi_h"].max()), w_meancurve_peak=float(w_grid[int(np.argmax(mean["chi_v"]))]),
               reader=reader, reps=reps, var=var, curves=dict(w=list(map(float, w_grid)), **{k: list(map(float, v)) for k, v in mean.items()}))
    if i2 is not None:
        res.update(w_e02=float(w_grid[i2]), s_e02=float(mean["mabs_h"][i2] / mean["mabs_v"][i2]), e_at=float(mean["e"][i2]))
    return res


# ---------------------------------------------------------------------------------------------------------------------
# the heat (theory_lg, the closed linear-Gaussian theory)
# ---------------------------------------------------------------------------------------------------------------------
def unit_betas(law, n_v, n_h, sigma0, beta_h, beta_v):
    """the unit-slope inverse temperatures (in W units) of rkm.ProbitRBM.set_betas(beta_h, beta_v) and of its logistic twin: sqrt(2/pi) g_l."""
    c_h = n_v * sigma0 * math.sqrt(2 / math.pi); c_v = n_h * sigma0 * math.sqrt(2 / math.pi)
    g_h = math.sqrt(beta_h * n_v) / c_h; g_v = math.sqrt(beta_v * n_h) / c_v
    return math.sqrt(2 / math.pi) * g_h, math.sqrt(2 / math.pi) * g_v


def heat_init(law, bh, bv, lam2, n_v, n_h):
    """Q0, sigma0 and sigma_lin0 per spin from the closed theory at the init couplings (singular values squared lam2)."""
    t = LG.heat(law, bh, bv, lam2, n_v, n_h)
    n = n_v + n_h
    sig = (t["beta_eff_v"] - t["beta_eff_h"]) * t["Q"]           # probit: the effective-temperature form; logistic: exact (beta_eff = beta)
    return dict(Q0=t["Q"], sigma0=sig / n, sigma_lin0=t["sigma_lin"] / n, V_h=t["V_h"], V_v=t["V_v"], beta_eff_h=t["beta_eff_h"], beta_eff_v=t["beta_eff_v"], G=t["G"])


def w_c(law, V_h, V_v):
    sh = float(fprime(law, math.sqrt(V_h) * GH_X) @ GH_W); sv = float(fprime(law, math.sqrt(V_v) * GH_X) @ GH_W)
    return (sh * sv) ** -0.5


# heat_at_e with an empirical visible pattern: theory_lg's 'gauss' kind averages over Gauss-Hermite nodes; here the visible layer averages
# over the data pattern's grouped values (theory_lg.layer / layer_m generalized; the hidden layer stays Gaussian)
class _Pat:
    def __init__(self, vals, wts):
        self.vals, self.wts = np.asarray(vals, float), np.asarray(wts, float)


def _layer_m(law, mu, V, kind):
    if isinstance(kind, _Pat):
        if mu == 0:
            M, n, sl = LG.unit(law, 0.0, V); return 0.0, 0.0, n, sl
        vals = [LG.unit(law, mu * z, V) for z in kind.vals]
        M = np.array([v[0] for v in vals]); n = np.array([v[1] for v in vals]); sl = np.array([v[2] for v in vals])
        w = kind.wts
        return float(w @ M ** 2), float(w @ (kind.vals * M)), float(w @ n), float(w @ sl)
    return LG.layer_m(law, mu, V, kind)


def heat_at_e2(law, bh, bv, lam2, nv, nh, e, s, kind_v, kind_h="gauss"):
    """theory_lg.heat_at_e with separate mode shapes for the two layers (kind_v may be a _Pat of the data pattern)."""
    p0 = LG.heat(law, bh, bv, lam2, nv, nh)
    mv_t = math.sqrt(e / s); mh_t = math.sqrt(e * s)
    Vh, Vv = p0["V_h"], p0["V_v"]
    for _ in range(10):
        muv = brentq(lambda m: _layer_m(law, m, Vv, kind_v)[1] - mv_t, 0.0, 60.0); muh = brentq(lambda m: _layer_m(law, m, Vh, kind_h)[1] - mh_t, 0.0, 60.0)
        qv = _layer_m(law, muv, Vv, kind_v)[0]; qh = _layer_m(law, muh, Vh, kind_h)[0]
        t = _heat_q(law, bh, bv, lam2, nv, nh, qv, qh, kind_v, kind_h, (Vh, Vv), muv, muh)
        if abs(t["V_h"] - Vh) < 1e-7 and abs(t["V_v"] - Vv) < 1e-7:
            break
        Vh, Vv = t["V_h"], t["V_v"]
    return t["Q"] / p0["Q"], qv, qh, p0, t


def _heat_q(law, bh, bv, lam2, nv, nh, q_v, q_h, kind_v, kind_h, V0, muv, muh, iters=60):
    """theory_lg.heat at given mode amplitudes (mu) with separate shapes; field variances iterated (the amplitudes held fixed)."""
    lam2 = np.asarray(lam2, float); Vh, Vv = V0
    for _ in range(iters):
        _, _, n_h, sl_h = _layer_m(law, muh, Vh, kind_h); _, _, n_v, sl_v = _layer_m(law, muv, Vv, kind_v)
        b_h, b_v = bh * sl_h, bv * sl_v
        g = b_h * b_v * lam2
        Xv = (n_v + b_v ** 2 * lam2 * n_h) / (1 - g ** 2); Xh = (n_h + b_h ** 2 * lam2 * n_v) / (1 - g ** 2)
        Vh_new = bh ** 2 * float((lam2 * Xv).sum()) / nh; Vv_new = bv ** 2 * float((lam2 * Xh).sum()) / nv
        if abs(Vh_new - Vh) < 1e-10 and abs(Vv_new - Vv) < 1e-10:
            Vh, Vv = Vh_new, Vv_new; break
        Vh, Vv = 0.5 * (Vh + Vh_new), 0.5 * (Vv + Vv_new)
    S = float((lam2 / (1 + g)).sum())
    return dict(Q=(b_v * n_h - b_h * n_v) * S, V_h=Vh, V_v=Vv)


def k_e_pred(law, bh, bv, lam2, nv, nh, s, xi, e=0.2):
    vals, wts = group(xi, 120)
    r, qv, qh, p0, t = heat_at_e2(law, bh, bv, lam2, nv, nh, e, s, _Pat(vals, wts), "gauss")
    return (1 - r) / e, dict(Q_ratio=r, q_v=qv, q_h=qh)
