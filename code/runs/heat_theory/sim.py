"""Planted static two-temperature machines: heat, entropy production and frozen fractions on sampled chains (task e4-heat-theory).

Conventions (as clln_edges/rkm_noneq.py): +-1 spins, E = -v W h - a v - b h, hidden then visible half step.
logistic: P(s=+1|F) = sigmoid(2 beta F)            log-odds L = 2 beta F           unit-slope response f = tanh
probit:   P(s=+1|F) = Phi(g F), beta0 = sqrt(2/pi) g  log-odds L = ln Phi/Phi(-)     unit-slope response f(x) = erf(sqrt(pi) x / 2), x = beta0 F
Heat Q = <E after hidden step> - <E before> = <Delta E_h> (absorbed from the hidden bath per sweep); sigma = medium EP per sweep.
"""
from __future__ import annotations
import math
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)
SQ2 = math.sqrt(2.0)
L1P = 2.0 * math.sqrt(2.0 / math.pi)


def logodds(law, a):
    if law == "logistic":
        return 2.0 * a
    m = torch.erf(a / SQ2)
    L = torch.log1p(m) - torch.log1p(-m)
    big = a.abs() > 5.0
    if bool(big.any()):
        ab = a[big]; L[big] = torch.special.log_ndtr(ab) - torch.special.log_ndtr(-ab)
    return L


def pplus(law, a):
    return torch.sigmoid(2.0 * a) if law == "logistic" else 0.5 * (1.0 + torch.erf(a / SQ2))


def meanresp(law, a):
    return torch.tanh(a) if law == "logistic" else torch.erf(a / SQ2)


class Machine:
    """W (N_v, N_h); gains: logistic beta_h, beta_v (a = beta F); probit g_h, g_v (a = g F). lin_h, lin_v: linear inverse temperatures."""

    def __init__(self, W, law, beta_h, beta_v, a=None, b=None):
        self.W = torch.as_tensor(W, dtype=torch.float64); self.law = law
        self.nv, self.nh = self.W.shape
        self.a = torch.zeros(self.nv) if a is None else torch.as_tensor(a, dtype=torch.float64)
        self.b = torch.zeros(self.nh) if b is None else torch.as_tensor(b, dtype=torch.float64)
        # beta_h, beta_v are the LINEAR inverse temperatures in both laws; the probit gain is g = beta / sqrt(2/pi)
        self.bh, self.bv = float(beta_h), float(beta_v)
        if law == "logistic":
            self.kh, self.kv = self.bh, self.bv
        else:
            self.kh, self.kv = self.bh / math.sqrt(2 / math.pi), self.bv / math.sqrt(2 / math.pi)

    def run(self, v0, n_sweeps, burn, gen, u=None, xi=None, record_means=True):
        W, law = self.W, self.law
        v = v0.clone(); B = v.shape[0]
        ah = (v @ W + self.b) * self.kh
        h = torch.where(torch.rand(ah.shape, generator=gen) < pplus(law, ah), 1.0, -1.0)
        acc = dict(Q=0.0, Qv=0.0, sh=0.0, sv=0.0, lh=0.0, lv=0.0, fh=0.0, fv=0.0, Eint_A=0.0, Eint_B=0.0)
        Q_c = torch.zeros(B)
        cm_v = torch.zeros_like(v); cm_h = torch.zeros(B, self.nh)
        c1_v = torch.zeros_like(v); c1_h = torch.zeros(B, self.nh); half = burn + (n_sweeps - burn) // 2
        mu2_h = 0.0; mu2_v = 0.0; nrec = 0
        mser = []; mhser = []; Qser = []
        for t in range(n_sweeps):
            Fh = v @ W
            ah = (Fh + self.b) * self.kh
            p = pplus(law, ah); L = logodds(law, ah)
            hn = torch.where(torch.rand(ah.shape, generator=gen) < p, 1.0, -1.0)
            dh = hn - h
            dEh = -((Fh + self.b) * dh).sum(1)
            s_h = 0.5 * (dh * L).sum(1); l_h = 0.5 * 2 * self.bh * ((Fh + self.b) * dh).sum(1)
            muh = meanresp(law, ah); sl_h = slope_mean(law, ah)
            Fv = hn @ W.T
            av = (Fv + self.a) * self.kv
            p = pplus(law, av); L = logodds(law, av)
            vn = torch.where(torch.rand(av.shape, generator=gen) < p, 1.0, -1.0)
            dv = vn - v
            dEv = -((Fv + self.a) * dv).sum(1)
            s_v = 0.5 * (dv * L).sum(1); l_v = 0.5 * 2 * self.bv * ((Fv + self.a) * dv).sum(1)
            muv = meanresp(law, av); sl_v = slope_mean(law, av)
            if t >= burn:
                acc["Q"] += float(dEh.mean()); acc["Qv"] += float(dEv.mean())
                acc["sh"] += float(s_h.mean()); acc["sv"] += float(s_v.mean())
                acc["lh"] += float(l_h.mean()); acc["lv"] += float(l_v.mean())
                acc["fh"] += float((dh != 0).double().mean()); acc["fv"] += float((dv != 0).double().mean())
                acc["Eint_A"] += float(-(Fh * hn).sum(1).mean()); acc["Eint_B"] += float(-(Fv * vn).sum(1).mean())
                Q_c += dEh
                if u is not None:
                    mser.append((vn @ torch.as_tensor(u)) / math.sqrt(self.nv)); mhser.append((hn @ torch.as_tensor(xi)) / math.sqrt(self.nh))
                Qser.append(float(dEh.mean()))
                cm_v += vn; cm_h += hn
                if t < half:
                    c1_v += vn; c1_h += hn
                mu2_h += float((muh ** 2).mean()); mu2_v += float((muv ** 2).mean()); nrec += 1
                acc.setdefault("slh", 0.0); acc.setdefault("slv", 0.0); acc["slh"] += float(sl_h.mean()); acc["slv"] += float(sl_v.mean())
            h, v = hn, vn
        n = nrec
        out = {k: x / n for k, x in acc.items()}
        out["sigma"] = out["sh"] + out["sv"]; out["sigma_lin"] = out["lh"] + out["lv"]
        out["Q_se"] = float((Q_c / n).std() / math.sqrt(B))
        Mv = cm_v / n; Mh = cm_h / n
        out["q_v"] = float((Mv ** 2).mean()); out["q_h"] = float((Mh ** 2).mean())
        n1 = half - burn; n2 = n - n1
        M1v = c1_v / n1; M2v = (cm_v - c1_v) / n2; M1h = c1_h / n1; M2h = (cm_h - c1_h) / n2
        out["q_v_split"] = float((M1v * M2v).mean()); out["q_h_split"] = float((M1h * M2h).mean())
        out["n_v"] = 1 - mu2_v / n; out["n_h"] = 1 - mu2_h / n          # sampling-noise variance per spin, 1 - <mu^2>
        if u is not None:
            mv = (Mv @ torch.as_tensor(u)).abs() / math.sqrt(self.nv); mh = (Mh @ torch.as_tensor(xi)).abs() / math.sqrt(self.nh)
            out["m_v"] = float(mv.mean()); out["m_h"] = float(mh.mean()); out["e"] = float((mv * mh).mean())
            uu = torch.as_tensor(u); xx = torch.as_tensor(xi); sn = math.sqrt(self.nv * self.nh)
            es = 0.5 * ((M1v @ uu) * (M2h @ xx) + (M2v @ uu) * (M1h @ xx)) / sn
            out["e_split"] = float(es.mean())
            Mt = torch.stack(mser); Mht = torch.stack(mhser)   # per-spin overlaps m = u.v / sqrt(N_v), u unit
            out["chi_v_conn"] = float(self.nv * ((Mt ** 2).mean() - Mt.abs().mean() ** 2)); out["chi_h_conn"] = float(self.nh * ((Mht ** 2).mean() - Mht.abs().mean() ** 2))
            out["m2_v"] = float((Mt ** 2).mean()); out["m2_h"] = float((Mht ** 2).mean()); out["mvmh"] = float((Mt * Mht).mean())
            out["mv2_split"] = float(((M1v @ uu) * (M2v @ uu)).mean() / self.nv); out["mh2_split"] = float(((M1h @ xx) * (M2h @ xx)).mean() / self.nh)
        out["v"] = v; out["h"] = h
        return out


def bulk(nv, nh, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(nv, nh, generator=g)


def unit_mode(n, kind, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "uniform":
        x = torch.where(torch.rand(n, generator=g) < 0.5, 1.0, -1.0)
    else:
        x = torch.randn(n, generator=g)
    return x / x.norm()


def gauss_E(fun, mu, V, n=80):
    """E fun(x), x ~ N(mu, V), Gauss-Hermite."""
    z, w = np.polynomial.hermite_e.hermegauss(n)
    x = mu + math.sqrt(max(V, 0.0)) * z
    return float((w * fun(x)).sum() / w.sum())


def slope_mean(law, a):
    """unit-slope response derivative at the link argument a: logistic sech^2(a) = 1 - tanh^2 a; probit exp(-a^2/2) (f(x) = erf(sqrt(pi) x/2), x = sqrt(2/pi) a)."""
    return 1.0 - torch.tanh(a) ** 2 if law == "logistic" else torch.exp(-0.5 * a * a)
