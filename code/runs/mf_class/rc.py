"""Exact reduced chain of the two-temperature RBM with rank-one couplings (e4-mf-class).

Model. N_v visible and N_h hidden +-1 units, W_ij = (w / sqrt(N_v N_h)) xi_i eta_j, no biases, alternating block
updates: P(h_j = +1 | v) = F(phi_j / T_h), P(v_i = +1 | h) = F(psi_i / T_v). After the gauge h_j -> eta_j h_j,
v_i -> xi_i v_i every unit of a layer sees the same field, so one half-sweep is one binomial draw:

    n_h ~ Bin(N_h, (1 + f(K_h m_v)) / 2),   m_h = 2 n_h / N_h - 1
    n_v ~ Bin(N_v, (1 + f(K_v m_h)) / 2),   m_v = 2 n_v / N_v - 1

with f(x) = 2 F(x) - 1 normalised to unit slope (tanh for the logistic law, erf(sqrt(pi) x / 2) for the probit
law), K_h = w sqrt(N_v / N_h) / T_h, K_v = w sqrt(N_h / N_v) / T_v, so that g = K_h K_v = w^2 / (T_h T_v) and
K_h / K_v = tau / r with tau = T_v / T_h and r = N_h / N_v. The overlap m_v = xi . v / N_v is the paper's
u1 . s / sqrt(N_v) for u1 = xi / sqrt(N_v).

Optional annealed bulk: an extra Gaussian field of standard deviation d_l (in the units of the argument of f) on
every unit of layer l, fresh at each half-sweep; it models the random bulk of W at mean-field level. Then the mean
response is E_z f(x + d z) and the conditional count variance N (1 - E_z f(x + d z)^2) (Poisson binomial).

Three solvers:
  mc_chain        Monte Carlo of the exact binomial chain (or its Gaussian-kernel version with bulk), vectorised
                  over chains (numpy). Exact for d = 0.
  lattice_to      exact transfer operator on the integer lattice n_v = 0..N_v (d = 0 only; N up to a few 10^3).
  TO              Nystrom transfer operator with the Gaussian kernel of exact mean and variance (trapezoid rule,
                  spectrally accurate for spacing <= half the kernel width). Differs from the exact chain by the
                  binomial third and higher cumulants, a relative O(1/N) effect (checked against lattice_to).
"""
import math

import numpy as np
from scipy import linalg, special, stats

SQPI2 = math.sqrt(math.pi) / 2
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(60)
_GH_W = _GH_W / _GH_W.sum()
CUBIC = {"logistic": 1.0 / 3.0, "probit": math.pi / 12.0}     # f(x) = x - c x^3 + ...
U_STAR = 1.0 - special.gamma(0.25) ** 4 / (24 * math.pi ** 2)   # Curie-Weiss Binder value, 0.27052...


def f_law(law):
    if law == "logistic":
        return np.tanh
    if law == "probit":
        return lambda x: special.erf(SQPI2 * x)
    raise ValueError(law)


def response(law, d=0.0):
    """mean response mu(x) = E f(x + d z) and conditional variance per unit q(x) = 1 - E f(x + d z)^2."""
    f = f_law(law)
    if d == 0.0:
        return f, (lambda x: 1.0 - f(x) ** 2)
    if law == "probit":
        s = math.sqrt(1 + (math.pi / 2) * d * d)     # E erf(a(x + d z)) = erf(a x / sqrt(1 + 2 a^2 d^2)), a = sqrt(pi)/2
        mu = lambda x: special.erf(SQPI2 * x / s)
    else:
        mu = lambda x: np.tensordot(f(np.asarray(x)[..., None] + d * _GH_X), _GH_W, axes=([-1], [0]))
    q = lambda x: 1.0 - np.tensordot(f(np.asarray(x)[..., None] + d * _GH_X) ** 2, _GH_W, axes=([-1], [0]))
    return mu, q


def gains(g, tau, r):
    """K_h, K_v from the loop gain g = K_h K_v and rho = K_h / K_v = tau / r."""
    rho = tau / r
    return math.sqrt(g * rho), math.sqrt(g / rho)


def sizes(N, r, which="star", tau=1.0):
    """(N_v, N_h) with r = N_h / N_v; N is N_v ('v'), sqrt(N_v N_h) ('geom') or N_* ('star')."""
    if which == "v":
        nv = N
    elif which == "geom":
        nv = N / math.sqrt(r)
    else:   # N_* = N_v N_h (1 + tau) / (N_h + tau N_v) = N_v r (1 + tau) / (r + tau)
        nv = N * (r + tau) / (r * (1 + tau))
    return int(round(nv)), int(round(nv * r))


def landau(Nv, Nh, Kh, Kv, law, dh=0.0, dv=0.0):
    """Leading-order (quartic) theory of the composed visible map m' = G m - c_v m^3 + Xi at the given gains.
    G is the renormalised loop gain, c_v the cubic coefficient, v_v the noise variance at m = 0."""
    mu_h, q_h = response(law, dh)
    mu_v, q_v = response(law, dv)
    e = 1e-4
    sh = (mu_h(e) - mu_h(-e)) / (2 * e)          # slopes at 0 (1 without bulk)
    sv = (mu_v(e) - mu_v(-e)) / (2 * e)
    def cub(mu, s):                              # mu(x) = s x - C x^3 + ...: C from a small-x fit
        xs = np.array([0.02, 0.04, 0.06])
        y = (s * xs - mu(xs)) / xs ** 3
        return float(np.polyfit(xs ** 2, y, 1)[1])
    ch, cv = cub(mu_h, sh), cub(mu_v, sv)
    kh, kv = Kh * sh, Kv * sv                     # renormalised gains
    G = kh * kv
    Ch, Cv = ch * Kh ** 3, cv * Kv ** 3           # m_h = kh m - Ch m^3; m_v' = kv m_h - Cv m_h^3
    c_v = kv * Ch + Cv * kh ** 3
    rh, rv = float(q_h(0.0)), float(q_v(0.0))
    v_v = kv ** 2 * rh / Nh + rv / Nv
    c_h = kh * Cv + Ch * kv ** 3
    v_h = kh ** 2 * rv / Nv + rh / Nh
    return dict(G=G, kh=kh, kv=kv, c_v=c_v, v_v=v_v, c_h=c_h, v_h=v_h, r_h=rh, r_v=rv,
                scale_v=(v_v / c_v) ** 0.25, X=(G - 1) / math.sqrt(c_v * v_v), quartic_x=c_v / (2 * Nv * v_v))


# ---------------------------------------------------------------------------------------------------------------------
# Monte Carlo of the chain
# ---------------------------------------------------------------------------------------------------------------------
def mc_chain(Nv, Nh, Kh, Kv, law, n_chains, n_sweeps, burn=0, m0=None, seed=0, dh=0.0, dv=0.0, record=True, thin=1):
    """Returns arrays (T, B) of m_v (after the visible half-step) and m_h (after the hidden half-step of the same sweep).
    Exact binomial draws without bulk; Gaussian draws of exact mean and variance with an annealed bulk."""
    rng = np.random.default_rng(seed)
    mu_h, q_h = response(law, dh)
    mu_v, q_v = response(law, dv)
    if m0 is None:
        mv = 2.0 * rng.binomial(Nv, 0.5, n_chains) / Nv - 1.0
    else:
        mv = np.full(n_chains, float(m0))
    out_v, out_h = [], []
    exact = dh == 0.0 and dv == 0.0
    for t in range(n_sweeps):
        a = mu_h(Kh * mv)
        if exact:
            mh = 2.0 * rng.binomial(Nh, 0.5 * (1 + a)) / Nh - 1.0
        else:
            mh = a + np.sqrt(np.maximum(q_h(Kh * mv), 0) / Nh) * rng.standard_normal(n_chains)
        b = mu_v(Kv * mh)
        if exact:
            mv = 2.0 * rng.binomial(Nv, 0.5 * (1 + b)) / Nv - 1.0
        else:
            mv = b + np.sqrt(np.maximum(q_v(Kv * mh), 0) / Nv) * rng.standard_normal(n_chains)
        if record and t >= burn and (t - burn) % thin == 0:
            out_v.append(mv.copy()); out_h.append(mh.copy())
    return np.array(out_v), np.array(out_h)


def moments(M, N):
    """Moments pooled over a (T, B) array."""
    F = M.reshape(-1)
    m2 = np.mean(F ** 2); m4 = np.mean(F ** 4); ma = np.mean(np.abs(F)); m1 = np.mean(F)
    return dict(m2=m2, m4=m4, mabs=ma, U=1 - m4 / (3 * m2 ** 2), chi=N * (m2 - m1 ** 2), chiabs=N * (m2 - ma ** 2))


def tau_int_series(x, c=6.0):
    """Integrated autocorrelation time of a (T, B) series, chain-averaged autocovariance, Sokal window c."""
    x = x - x.mean()
    T = x.shape[0]
    fx = np.fft.rfft(x, n=2 * T, axis=0)
    acov = np.fft.irfft(fx * np.conj(fx), axis=0)[:T].mean(1) / np.arange(T, 0, -1)
    rho = acov / acov[0]
    tau = 1.0
    for W in range(1, T):
        tau = 1 + 2 * rho[1:W + 1].sum()
        if W >= c * tau:
            break
    return float(tau)


# ---------------------------------------------------------------------------------------------------------------------
# Exact lattice transfer operator (no bulk)
# ---------------------------------------------------------------------------------------------------------------------
def lattice_to(Nv, Nh, Kh, Kv, law):
    f = f_law(law)
    nv = np.arange(Nv + 1); nh = np.arange(Nh + 1)
    mv = 2.0 * nv / Nv - 1; mh = 2.0 * nh / Nh - 1
    A = stats.binom.pmf(nh[None, :], Nh, 0.5 * (1 + f(Kh * mv))[:, None])     # (Nv+1, Nh+1)
    B = stats.binom.pmf(nv[None, :], Nv, 0.5 * (1 + f(Kv * mh))[:, None])     # (Nh+1, Nv+1)
    return _finish(A, B, mv, mh, Nv, Nh, mu_h=f(Kh * mv), mu_v=f(Kv * mh))


# ---------------------------------------------------------------------------------------------------------------------
# Nystrom transfer operator
# ---------------------------------------------------------------------------------------------------------------------
def TO(Nv, Nh, Kh, Kv, law, dh=0.0, dv=0.0, res=0.5, nsd=8.0, Lv=None, Lh=None, nmax=9000):
    mu_h, q_h = response(law, dh)
    mu_v, q_v = response(law, dv)
    L = landau(Nv, Nh, Kh, Kv, law, dh, dv)
    sv, sh = 1 / math.sqrt(Nv), 1 / math.sqrt(Nh)
    kh, kv = L["kh"], L["kv"]
    hv = res * min(sv, sh / max(kh, 1e-9) * math.sqrt(q_h(0.0)))
    hh = res * min(sh, sv / max(kv, 1e-9) * math.sqrt(q_v(0.0)))
    if Lv is None:
        mstar = math.sqrt(max(L["G"] - 1, 0) / L["c_v"])
        spread = L["scale_v"] if L["G"] >= 1 else min(L["scale_v"], math.sqrt(L["v_v"] / (1 - L["G"] ** 2)))
        Lv = min(1.0, mstar + nsd * max(spread, sv))
    if Lh is None:
        Lh = min(1.0, float(abs(mu_h(kh / max(kh, 1e-12) * Kh * Lv))) + nsd * sh)
    nV = int(2 * Lv / hv) + 1; nH = int(2 * Lh / hh) + 1
    if max(nV, nH) > nmax:
        raise MemoryError(f"grid {nV} x {nH} exceeds nmax {nmax}")
    mv = np.linspace(-Lv, Lv, nV); mh = np.linspace(-Lh, Lh, nH)
    a_mu = mu_h(Kh * mv); a_sd = np.sqrt(np.maximum(q_h(Kh * mv), 1e-300) / Nh)
    A = stats.norm.pdf(mh[None, :], a_mu[:, None], a_sd[:, None])
    b_mu = mu_v(Kv * mh); b_sd = np.sqrt(np.maximum(q_v(Kv * mh), 1e-300) / Nv)
    B = stats.norm.pdf(mv[None, :], b_mu[:, None], b_sd[:, None])
    A /= A.sum(1, keepdims=True); B /= B.sum(1, keepdims=True)
    out = _finish(A, B, mv, mh, Nv, Nh, mu_h=a_mu, mu_v=b_mu)
    out.update(grid=(nV, nH), Lv=Lv, Lh=Lh, landau=L)
    return out


def _finish(A, B, mv, mh, Nv, Nh, mu_h, mu_v):
    P = A @ B
    n = P.shape[0]
    # stationary distribution: solve pi (P - I) = 0 with sum 1
    M = (P - np.eye(n)).T
    M[-1, :] = 1.0
    rhs = np.zeros(n); rhs[-1] = 1.0
    pv = linalg.solve(M, rhs)
    pv = np.maximum(pv, 0); pv /= pv.sum()
    ph = pv @ A
    def mom(p, m, N):
        m2 = p @ m ** 2; m4 = p @ m ** 4; ma = p @ np.abs(m); m1 = p @ m
        return dict(m1=m1, m2=m2, m4=m4, mabs=ma, U=1 - m4 / (3 * m2 ** 2), chi=N * (m2 - m1 ** 2), chiabs=N * (m2 - ma ** 2))
    V = mom(pv, mv, Nv); H = mom(ph, mh, Nh)
    # integrated autocorrelation time of m_v (two-step chain): y = Z m with Z = (I - P + 1 pi)^-1
    Z = np.eye(n) - P + np.outer(np.ones(n), pv)
    y = linalg.solve(Z, mv - pv @ mv)
    S = pv @ ((mv - pv @ mv) * y)
    tau_v = 2 * S / V["chi"] * Nv - 1
    # same for |m_v| (the within-well relaxation)
    ma = np.abs(mv) - V["mabs"]
    ya = linalg.solve(Z, ma)
    tau_abs = 2 * (pv @ (ma * ya)) / (pv @ ma ** 2) - 1
    # energies: <m_v^t m_h^t> and <m_v^t m_h^{t-1}> (m_h^{t-1} precedes m_v^t)
    e_same = pv @ (mv * mu_h)
    e_prev = ph @ (mh * mu_v)
    return dict(v=V, h=H, tau_int_v=float(tau_v), tau_int_absv=float(tau_abs), e_same=float(e_same), e_prev=float(e_prev),
                pv=pv, ph=ph, mv=mv, mh=mh)
