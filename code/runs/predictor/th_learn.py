"""Task e4-th-peak: the reduced learning dynamics of the general two-temperature machine up to and through its first transition.

Inputs: the law, the layer sizes, tau, the nominal bulk field variances V_h, V_v, the probit gains g_h, g_v (in W units), the initial couplings W0,
the training rate and the data (spins). Nothing from any training row.

The PCD-1 rule of the landed trainer (experiments/e4_rkm_disorder.Run.update, probit branch) in expectation:
    dW = (rate/2) (<x y^T>_data - <v h^T>_model),  da = (rate/2) (<x>_data - <v>_model),  db = (rate/2) (<y>_data - <h>_model)
is projected on the first feature, the visible pattern xi (data alone, pred_data.visible_pattern) and the hidden direction it grows along,
eta0 = W0^T xi_hat / r0 (r0 = |W0^T xi_hat|): W = W0 + theta xi_hat eta0^T. Three coordinates:
    theta   the learned mode strength; the data see the mode amplitude sigma_d = r0 + theta (the coherent part of W0 along xi joins the mode)
            d theta / dt = (rate/2) sqrt(N_v N_h) (C_data - e_model),  C_data = E_x[m0(x) M_h^d(m0(x))],
            M_h^d(m) = <eta_j f(K_h^d eta_j m + H_h eta_j + sqrt(V_h (1 - m^2)) z)>, K_h^d = sqrt(2/pi) g_h sigma_d sqrt(N_v / N_h)
            (the hidden response to a data image: its mode field, the hidden bias, and the bulk field of the image's part orthogonal to xi);
    H_v     the visible bias as a field along xi in unit-slope units, sqrt(2/pi) g_v (a . xi) / N_v:
            d H_v / dt = sqrt(2/pi) g_v (rate/2) (mbar - <m_v>_model), mbar = <m0>_data;
    H_h     the hidden bias along eta, sqrt(2/pi) g_h (b . eta) / N_h:  d H_h / dt = sqrt(2/pi) g_h (rate/2) (E_x M_h^d(m0) - <m_h>_model).
The coupling the rows report is w = sqrt(2/pi) sqrt(g_h g_v) sigma_1(W0 + theta xi_hat eta0^T) (experiments/e4_rkm_disorder.effective_coupling
for rkm.ProbitRBM: the top singular value, computed here exactly from W0). The model moments come from the field chain at (w, H_v, H_h)
(th_chain.FieldChain, stationary, data-started; the PCD chains track the slowly changing machine). Integrated with a step of dt updates.
"""
from __future__ import annotations
import math
import numpy as np
import pred_theory as T
from th_chain import FieldChain

SQ2PI = math.sqrt(2 / math.pi)


def top_sv(W0, xh, eta0, thetas):
    """sigma_1(W0 + theta xh eta0^T) on a grid of theta (power iteration warm-started)."""
    out = []; v = eta0.copy()
    for th in thetas:
        A = W0 + th * np.outer(xh, eta0)
        for _ in range(300):
            u = A @ v; u /= np.linalg.norm(u); v2 = A.T @ u; s = np.linalg.norm(v2); v2 /= s
            if np.linalg.norm(v2 - v) < 1e-10:
                v = v2; break
            v = v2
        out.append(s)
    return np.array(out)


class Learner:
    def __init__(self, law, n_v, n_h, tau, V_h, V_v, g_h, g_v, W0, rate, spins, xi, eta, var="marg", n_bins=64, circuit=None):
        self.law, self.n_v, self.n_h, self.tau, self.V_h, self.V_v = law, n_v, n_h, tau, V_h, V_v
        self.g_h, self.g_v, self.rate = g_h, g_v, rate
        self.pc = FieldChain(law, n_v, n_h, tau, V_h, V_v, xi, eta, var=var)
        xh = xi / math.sqrt(n_v); y = W0.T @ xh; self.r0 = float(np.linalg.norm(y)); self.eta0 = y / self.r0; self.xh = xh
        m0 = spins @ xi / n_v; self.m0 = m0; self.mbar = float(m0.mean())
        q = np.quantile(m0, (np.arange(n_bins) + 0.5) / n_bins); self.m0_bins = q           # equal-weight bins of the data overlap
        self.th_grid = np.linspace(0, 12 * max(self.r0, 1e-12) + 0.05, 1)  # replaced below
        s1_0 = top_sv(W0, xh, self.eta0, [0.0])[0]; self.s1_0 = s1_0
        th = np.linspace(0.0, 3.0 * s1_0, 241); self.th_grid = th; self.s1_grid = top_sv(W0, xh, self.eta0, th)
        self.wfac = SQ2PI * math.sqrt(g_h * g_v)
        self.circuit = circuit
        if circuit is not None:
            # the circuit's gains sqrt(beta N_other) / M, M the conductance sums |W| (+ |bias| + leak): mean over units, on the theta grid
            eh = np.abs(self.eta0) / np.abs(self.eta0).mean(); self.abs_eta = float(np.abs(eta).mean())
            self.Mh_grid = np.array([np.abs(W0 + t_ * np.outer(xh, self.eta0)).sum(0).mean() for t_ in th])
            self.Mv_grid = np.array([np.abs(W0 + t_ * np.outer(xh, self.eta0)).sum(1).mean() for t_ in th])
            self.abs_xi = float(np.abs(xi).mean())

    def gains(self, theta, Hv=0.0, Hh=0.0):
        """(g_h, g_v) in W units at the current state (probit RBM: frozen; circuit: from the conductance sums, biases from the fields)."""
        if self.circuit is None:
            return self.g_h, self.g_v
        b = self.circuit["beta"]; lk = self.circuit["g_leak"]
        Mh = np.interp(theta, self.th_grid, self.Mh_grid); Mv = np.interp(theta, self.th_grid, self.Mv_grid)
        # |b_j| = |B| |eta_j| with B = H_h / (sqrt(2/pi) g_h): iterate once from the frozen gains
        Bh = Hh / (SQ2PI * self.g_h) * self.abs_eta; Av = Hv / (SQ2PI * self.g_v) * self.abs_xi
        return math.sqrt(b * self.n_v) / (Mh + Bh + lk), math.sqrt(b * self.n_h) / (Mv + Av + lk)

    def w_of(self, theta, Hv=0.0, Hh=0.0):
        gh, gv = self.gains(theta, Hv, Hh)
        return SQ2PI * math.sqrt(gh * gv) * float(np.interp(theta, self.th_grid, self.s1_grid))

    def data_hidden(self, theta, H_h, g_h=None):
        """(C_data, E_x M_h^d) at mode amplitude sigma_d = r0 + theta and hidden bias field H_h."""
        Kd = SQ2PI * (self.g_h if g_h is None else g_h) * (self.r0 + theta) * math.sqrt(self.n_v / self.n_h)
        p, wts = self.pc.ph, self.pc.wh; m = self.m0_bins
        x = (Kd * m[:, None] + H_h) * p[None, :]                                # (B, G)
        d = np.sqrt(np.maximum(self.V_h * (1 - m * m), 0))[:, None, None]
        y = T.f_law(self.law, x[..., None] + d * T.GH_X[None, None, :]) @ T.GH_W  # (B, G)
        M = (y * p[None]) @ wts
        return float((m * M).mean()), float(M.mean())

    def run(self, t_max, dt=10, reps=4, seed=0, n_sweeps=200, burn=50, record_chi=False, w_stop=None, t_factor=2.6):
        """integrate to t_max, or until w >= w_stop, or until t >= t_factor x the first time w reaches 1 (the plateau guard)."""
        rng = np.random.default_rng(seed)
        th, Hv, Hh, t = 0.0, 0.0, 0.0, 0
        rec = dict(t=[], w=[], theta=[], Hv=[], Hh=[], e=[], mv=[], mh=[], Cd=[], Mhd=[], chi_v=[], chi_h=[], m2_v=[], m2_h=[])
        while t <= t_max:
            w = self.w_of(th, Hv, Hh); gh, gv = self.gains(th, Hv, Hh)
            m0 = rng.choice(self.m0, 128 * reps, replace=True)
            o = self.pc.measure_f(w, Hv, Hh, m0, reps=reps, n_sweeps=n_sweeps, burn=burn, rng=rng)
            e_f = float(o["e"].mean()); mv = float(o["m_v"].mean()); mh = float(o["m_h"].mean())
            Cd, Mhd = self.data_hidden(th, Hh, gh)
            for k, v in (("t", t), ("w", w), ("theta", th), ("Hv", Hv), ("Hh", Hh), ("e", e_f), ("mv", mv), ("mh", mh), ("Cd", Cd), ("Mhd", Mhd),
                         ("chi_v", float(o["chi_v"].mean())), ("chi_h", float(o["chi_h"].mean())), ("m2_v", float(o["m2_v"].mean())), ("m2_h", float(o["m2_h"].mean()))):
                rec[k].append(v)
            if w_stop is not None and w >= w_stop:
                break
            if w >= 1.0 and not hasattr(self, "_t1"):
                self._t1 = t
            if hasattr(self, "_t1") and t >= t_factor * max(self._t1, 1):
                break
            h = 0.5 * self.rate * dt
            th += h * math.sqrt(self.n_v * self.n_h) * (Cd - e_f)
            Hv += SQ2PI * gv * h * (self.mbar - mv)
            Hh += SQ2PI * gh * h * (Mhd - mh)
            t += dt
        return {k: np.array(v) for k, v in rec.items()}
