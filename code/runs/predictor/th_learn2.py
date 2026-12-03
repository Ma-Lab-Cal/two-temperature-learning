"""Task e4-th-peak: the reduced learning dynamics with the learned hidden profile (version 2).

Version 1 (th_learn.Learner) grows the mode along the fixed direction xi_hat (x) eta0 and treats the hidden bias as a field along eta0.
Here the hidden side is resolved by the value of the initial pattern: every hidden unit j is labelled by z_j = sqrt(N_h) eta0_j (Gaussian;
eta0 = W0^T xi_hat / r0), and the dynamics carries, per bin of |z| (odd extension),
    P(z) = sqrt(N_h) (xi_hat^T W)_j      the hidden profile of the coupling along the visible pattern (P = r0 z at t = 0),
    B(z) = b_j                           the hidden bias.
In expectation the PCD-1 rule gives (rate/2) x
    dP/dt = sqrt(N_h N_v) (E_x[m0 mu^d(z, m0)] - <m_v mu^f(z, m_v)>_f),   dB/dt = E_x[mu^d(z, m0)] - <mu^f(z, m_v)>_f,
    mu^d(z, m) = E f(G_h (P(z) m + B(z)) + sqrt(V_h (1 - m^2)) Z),  mu^f(z, m) = E f(G_h (P(z) m + B(z)) + sqrt(V_h) Z),
with G_h = sqrt(2/pi) g_h sqrt(N_v / N_h) applied to P and sqrt(2/pi) g_h to B (unit-slope units), and the visible bias as the scalar field H_v along
xi (version 1; a follows the data mean, which is xi to 0.99). The machine's coupling w = sqrt(2/pi) sqrt(g_h g_v) sigma_1(W0 + xi_hat D^T),
D_j = (P(z_j) - r0 z_j) / sqrt(N_h), by warm-started power iteration. The model moments come from the reduced chain with this hidden pattern
p = P / rms(P) and the per-bin hidden field H_h(z) = sqrt(2/pi) g_h B(z) (ProfileChain).
"""
from __future__ import annotations
import math
import numpy as np
import pred_theory as T

SQ2PI = math.sqrt(2 / math.pi)


class ProfileChain:
    """the reduced chain with a visible pattern xi (grouped, field H_v xi_i) and a hidden pattern given per bin (values p_k, weights w_k,
    per-bin field H_k)."""

    def __init__(self, law, n_v, n_h, tau, V_h, V_v, xi, var="marg", m_grid=np.linspace(-1.05, 1.05, 841)):
        self.law, self.n_v, self.n_h, self.tau, self.r = law, n_v, n_h, tau, n_h / n_v
        self.d_h, self.d_v = math.sqrt(V_h), math.sqrt(V_v); self.var = var; self.mg = m_grid
        self.pv, self.wv = T.group(xi)

    def tables(self, K, p, w, d, N, H=None):
        x = K * p[None, :] * self.mg[:, None] + (0.0 if H is None else np.asarray(H)[None, :])
        mu, q = T.mu_q(self.law, x, d, self.var)
        M = (mu * p[None]) @ w; S2 = ((q * p[None] ** 2) @ w) / N
        return M, np.sqrt(np.maximum(S2, 0)), mu

    def measure(self, w, ph, wh, Hh, Hv, m_v0, n_chains=128, n_sweeps=300, burn=75, reps=1, rng=None, want_profile=False):
        Kh = w * math.sqrt(self.tau / self.r); Kv = w * math.sqrt(self.r / self.tau)
        Mh, Sh, muh = self.tables(Kh, ph, wh, self.d_h, self.n_h, Hh)
        Mv, Sv, _ = self.tables(Kv, self.pv, self.wv, self.d_v, self.n_v)
        sv = Hv / Kv; mg = self.mg
        mv = np.asarray(m_v0, float).copy(); B = mv.size
        XV = np.empty((n_sweeps, B)); XH = np.empty((n_sweeps, B))
        for t in range(n_sweeps):
            mh = np.clip(np.interp(mv, mg, Mh) + np.interp(mv, mg, Sh) * rng.standard_normal(B), -1, 1)
            mv = np.clip(np.interp(mh + sv, mg, Mv) + np.interp(mh + sv, mg, Sv) * rng.standard_normal(B), -1, 1)
            XV[t] = mv; XH[t] = mh
        XV = XV[burn:].reshape(-1, reps, n_chains); XH = XH[burn:].reshape(-1, reps, n_chains)
        out = {}
        for name, X, N in (("v", XV, self.n_v), ("h", XH, self.n_h)):
            x = X * math.sqrt(N)
            out[f"chi_{name}"] = (x ** 2).mean((0, 2)) - (np.abs(x).mean((0, 2))) ** 2
            out[f"m_{name}"] = X.mean((0, 2)); out[f"m2_{name}"] = (X ** 2).mean((0, 2))
        out["e"] = (XV.mean(0) * XH.mean(0)).mean(1)
        if want_profile:
            # <mu_k(m_v)> and <m_v mu_k(m_v)> over the sampled visible overlaps (the hidden units' conditional means given m_v)
            s = XV.reshape(-1)[:: max(1, XV.size // 4000)]
            idx = np.clip(np.searchsorted(mg, s), 1, mg.size - 1)
            mus = muh[idx]                                       # (S, G)
            out["prof_mu"] = mus.mean(0); out["prof_mmu"] = (s[:, None] * mus).mean(0)
        return out


class Learner2:
    def __init__(self, law, n_v, n_h, tau, V_h, V_v, g_h, g_v, W0, rate, spins, xi, var="marg", n_bins=120, m_bins=48, circuit=None, V_chain=None):
        """V_h, V_v: the nominal bulk field variances (independent units; they set the data's bulk field); V_chain = (V_h, V_v) for the model
        chain (default: the self-consistent paramagnetic variances of the closed linear-Gaussian theory at W0)."""
        self.law, self.n_v, self.n_h, self.tau, self.V_h, self.V_v = law, n_v, n_h, tau, V_h, V_v
        self.g_h0, self.g_v0, self.rate, self.circuit = g_h, g_v, rate, circuit
        if V_chain is None:
            import theory_lg as LG
            lam2 = np.linalg.svd(W0, compute_uv=False) ** 2; q0 = LG.heat(law, SQ2PI * g_h, SQ2PI * g_v, lam2, n_v, n_h); V_chain = (q0["V_h"], q0["V_v"])
        self.V_chain = tuple(float(x) for x in V_chain)
        self.W0 = W0; self.pc = ProfileChain(law, n_v, n_h, tau, self.V_chain[0], self.V_chain[1], xi, var=var)
        xh = xi / math.sqrt(n_v); y = W0.T @ xh; self.r0 = float(np.linalg.norm(y)); self.xh = xh
        z = y / self.r0 * math.sqrt(n_h); self.sign = np.sign(z); az = np.abs(z)
        order = np.argsort(az); edges = np.linspace(0, n_h, min(n_bins, n_h) + 1).astype(int)
        self.bin_of = np.empty(n_h, int); zk = []
        for k in range(edges.size - 1):
            sel = order[edges[k]:edges[k + 1]]; self.bin_of[sel] = k; zk.append(az[sel].mean())
        self.zk = np.array(zk); self.wk = np.diff(edges) / n_h
        m0 = spins @ xi / n_v; self.m0 = m0; self.mbar = float(m0.mean())
        self.mq = np.quantile(m0, (np.arange(m_bins) + 0.5) / m_bins)
        self._v = None

    def gains(self, D, Hv, Bk):
        if self.circuit is None:
            return self.g_h0, self.g_v0
        b = self.circuit["beta"]; lk = self.circuit["g_leak"]
        W = self.W0 + np.outer(self.xh, D)
        Mh = np.abs(W).sum(0).mean() + float(self.wk @ np.abs(Bk)); Mv = np.abs(W).sum(1).mean() + Hv / (SQ2PI * self.g_v0) * float(np.abs(self.pc.pv) @ self.pc.wv)
        return math.sqrt(b * self.n_v) / (Mh + lk), math.sqrt(b * self.n_h) / (Mv + lk)

    def sigma1(self, D):
        W = self.W0 + np.outer(self.xh, D)
        v = self._v if self._v is not None else W.T @ self.xh / np.linalg.norm(W.T @ self.xh)
        for _ in range(500):
            u = W @ v; u /= np.linalg.norm(u); v2 = W.T @ u; s = np.linalg.norm(v2); v2 /= s
            done = np.linalg.norm(v2 - v) < 1e-9; v = v2
            if done:
                break
        self._v = v; return s

    def state(self, P, Bk, Hv):
        D = (P - self.r0 * self.zk)[self.bin_of] * self.sign / math.sqrt(self.n_h)
        gh, gv = self.gains(D, Hv, Bk)
        w = SQ2PI * math.sqrt(gh * gv) * self.sigma1(D)
        rms = math.sqrt(float(self.wk @ P ** 2)); ph = P / rms
        Hk = SQ2PI * gh * Bk
        return w, gh, gv, ph, Hk, rms

    def data_terms(self, P, Bk, gh):
        G = SQ2PI * gh * math.sqrt(self.n_v / self.n_h); m = self.mq
        x = G * P[None, :] * m[:, None] + SQ2PI * gh * Bk[None, :]
        d = np.sqrt(np.maximum(self.V_h * (1 - m * m), 0))[:, None, None]
        mu = T.f_law(self.law, x[..., None] + d * T.GH_X[None, None, :]) @ T.GH_W      # (M, G)
        return (m[:, None] * mu).mean(0), mu.mean(0)

    def run(self, t_max=40000, dt=10, reps=2, seed=0, n_sweeps=200, burn=50, w_stop=1.46, t_factor=2.6, freeze_bias=False):
        rng = np.random.default_rng(seed)
        P = self.r0 * self.zk.copy(); Bk = np.zeros_like(P); Hv = 0.0; t = 0; t1 = None
        rec = dict(t=[], w=[], Hv=[], e=[], mv=[], mh=[], chi_v=[], chi_h=[], kurt_h=[], P=[], Hk=[], ph=[], Hh_proj=[])
        while t <= t_max:
            w, gh, gv, ph, Hk, rms = self.state(P, Bk, Hv)
            m0 = rng.choice(self.m0, 128 * reps, replace=True)
            o = self.pc.measure(w, ph, self.wk, Hk, Hv, m0, reps=reps, n_sweeps=n_sweeps, burn=burn, rng=rng, want_profile=True)
            kurt = float(self.wk @ ph ** 4)
            for k, v in (("t", t), ("w", w), ("Hv", Hv), ("e", float(o["e"].mean())), ("mv", float(o["m_v"].mean())), ("mh", float(o["m_h"].mean())),
                         ("chi_v", float(o["chi_v"].mean())), ("chi_h", float(o["chi_h"].mean())), ("kurt_h", kurt), ("Hh_proj", float(self.wk @ (Hk * ph)))):
                rec[k].append(v)
            rec["P"].append(P.copy()); rec["Hk"].append(Hk.copy()); rec["ph"].append(ph.copy())
            if w >= w_stop:
                break
            if w >= 1.0 and t1 is None:
                t1 = t
            if t1 is not None and t >= t_factor * max(t1, 1):
                break
            dmm, dmu = self.data_terms(P, Bk, gh)
            h = 0.5 * self.rate * dt
            P = P + h * math.sqrt(self.n_v * self.n_h) * (dmm - o["prof_mmu"]) * 1.0
            if not freeze_bias:
                Bk = Bk + h * (dmu - o["prof_mu"])
                Hv += SQ2PI * gv * h * (self.mbar - float(o["m_v"].mean()))
            t += dt
        out = {k: np.array(v) for k, v in rec.items()}
        out["wk"] = self.wk; out["zk"] = self.zk
        return out
