"""Task e4-th-peak: the reduced chain of e4-held-out-predict (pred_theory.PatternChain) with a field along the mode on each layer.

A field H_l along the layer's pattern (unit-slope units: every unit i of layer l gets the extra argument H_l p_i) enters the chain exactly as a
shift of the other layer's overlap: K_h p_j m_v + H_h p_j = K_h p_j (m_v + H_h / K_h). So the zero-field tables are reused with a shifted
argument, and a sequence of (w, H_v, H_h) points costs one table per w.
"""
from __future__ import annotations
import math
import numpy as np
import pred_theory as T


class FieldChain(T.PatternChain):
    def run_f(self, w, Hv, Hh, m_v0, n_sweeps=300, rng=None):
        Kh = w * math.sqrt(self.tau / self.r); Kv = w * math.sqrt(self.r / self.tau)
        Mh, Sh = self.tables(Kh, self.ph, self.wh, self.d_h, self.n_h)
        Mv, Sv = self.tables(Kv, self.pv, self.wv, self.d_v, self.n_v)
        sh, sv = Hh / Kh, Hv / Kv
        mv = np.asarray(m_v0, float).copy(); B = mv.size; mg = self.mg
        XV = np.empty((n_sweeps, B)); XH = np.empty((n_sweeps, B))
        for t in range(n_sweeps):
            a = mv + sh
            mh = np.interp(a, mg, Mh) + np.interp(a, mg, Sh) * rng.standard_normal(B)
            mh = np.clip(mh, -1, 1); b = mh + sv
            mv = np.interp(b, mg, Mv) + np.interp(b, mg, Sv) * rng.standard_normal(B)
            mv = np.clip(mv, -1, 1)
            XV[t] = mv; XH[t] = mh
        return XV, XH

    def measure_f(self, w, Hv, Hh, m_v0, n_chains=128, n_sweeps=300, burn=75, reps=1, rng=None):
        XV, XH = self.run_f(w, Hv, Hh, m_v0, n_sweeps, rng)
        XV = XV[burn:].reshape(-1, reps, n_chains); XH = XH[burn:].reshape(-1, reps, n_chains)
        out = {}
        for name, X, N in (("v", XV, self.n_v), ("h", XH, self.n_h)):
            x = X * math.sqrt(N)
            out[f"chi_{name}"] = (x ** 2).mean((0, 2)) - (np.abs(x).mean((0, 2))) ** 2
            out[f"mabs_{name}"] = np.abs(X.mean(0)).mean(1)
            out[f"m_{name}"] = X.mean((0, 2))
            out[f"m2_{name}"] = (X ** 2).mean((0, 2))
        out["e"] = (XV.mean(0) * XH.mean(0)).mean(1)
        return out


def curve(pc, W, HV, HH, start_rows, reps=8, seed=0):
    """chi_v, chi_h (reps,) at each (w, H_v, H_h) of a trajectory; returns arrays (P, reps)."""
    rng = np.random.default_rng(seed); cv, ch, e, mv, mh, q2v, q2h = [], [], [], [], [], [], []
    for w, hv, hh in zip(W, HV, HH):
        m0 = np.concatenate([rng.choice(start_rows, 128, replace=True) for _ in range(reps)])
        o = pc.measure_f(w, hv, hh, m0, reps=reps, rng=rng)
        cv.append(o["chi_v"]); ch.append(o["chi_h"]); e.append(o["e"]); mv.append(o["m_v"]); mh.append(o["m_h"]); q2v.append(o["m2_v"]); q2h.append(o["m2_h"])
    return dict(chi_v=np.array(cv), chi_h=np.array(ch), e=np.array(e), m_v=np.array(mv), m_h=np.array(mh), m2_v=np.array(q2v), m2_h=np.array(q2h))
