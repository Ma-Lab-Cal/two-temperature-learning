"""e4-logistic: the logistic counterpart of the general two-temperature RBM (rkm.ProbitRBM arms rbm_y*, rbm_1t).

Every conditional Phi(u) of rkm.ProbitRBM, u = g_layer x (linear field), is replaced by the logistic sigmoid(2 kappa u) with kappa = sqrt(2/pi),
so the log-odds slope at u = 0 is the probit's, L'(0) = 2 sqrt(2/pi). Hence the two linearized inverse temperatures beta_l = kappa g_l, their ratio
tau = g_h / g_v and every direction's effective coupling w_eff = sqrt(2/pi) sqrt(g_h g_v) |W^T u| are the probit machine's exactly; only the
link's shape differs (logistic tails). The sampling chain is rkm_noneq.LogisticChain(beta_h = kappa g_h, beta_v = kappa g_v): its heat and entropy
production use the logistic log-odds L(a) = 2a. Everything else (data, init, rate, rule, clip, checkpoints, records) is the probit row unchanged.

install() patches rkm.ProbitRBM -> LogitRBM and rkm_noneq.chain_of; call it BEFORE the driver's own install.
"""
from __future__ import annotations

import math

import torch

from clln_edges import rkm
from clln_edges import rkm_noneq as Q

KAPPA = math.sqrt(2.0 / math.pi)
_ProbitRBM = rkm.ProbitRBM
_chain_of = Q.chain_of


class LogitRBM(_ProbitRBM):
    link = "logistic"

    @staticmethod
    def phi(u):
        return torch.sigmoid(2.0 * KAPPA * u)

    def mean_h(self, x):
        return torch.tanh(KAPPA * self.field_h(x))

    def mean_v(self, y):
        return torch.tanh(KAPPA * self.field_v(y))


def chain_of(model, beta_paper: float = 0.1):
    if isinstance(model, LogitRBM):
        return Q.LogisticChain(model.W, model.a, model.b, beta_h=KAPPA * model.g_h, beta_v=KAPPA * model.g_v)
    return _chain_of(model, beta_paper)


_run_chain_cpu = Q.run_chain


def run_chain_gpu(chain, v0, n_sweeps, gen, dirs_v=None, dirs_h=None, h0=None, accumulate_from=None, chain_means_from=None):
    """rkm_noneq.run_chain with the sweeps on CUDA (float64), the same bookkeeping and the same returned record (numpy / CPU tensors). The CUDA
    stream is seeded by one draw from the caller's CPU generator, so repeated calls get fresh numbers; the random stream differs from the CPU one."""
    dev = torch.device("cuda")
    seed = int(torch.randint(0, 2 ** 62, (1,), generator=gen).item())
    g = torch.Generator(device=dev).manual_seed(seed)
    v = v0.double().to(dev); B = v.shape[0]
    W = chain.W.to(dev); gh = chain.gain_h().to(dev); gv = chain.gain_v().to(dev); L1 = chain.L1
    bh = (chain.b + chain.field_h).to(dev); av_ = (chain.a + chain.field_v).to(dev); sh_ = chain.shift_h.to(dev); sv_ = chain.shift_v.to(dev)
    dv_ = dirs_v.to(dev) if dirs_v is not None else None; dh_ = dirs_h.to(dev) if dirs_h is not None else None
    if h0 is None:
        p, _ = chain.p_and_L((v @ W + bh[None]) * gh[None] + sh_[None])
        h = torch.where(torch.rand(p.shape, generator=g, device=dev, dtype=torch.float64) < p, 1.0, -1.0).double()
    else:
        h = h0.double().to(dev)
    mv, mh, sh, sv, lh, lv, dEh, dEv, fh, fv = [], [], [], [], [], [], [], [], [], []
    acc_vh = acc_v = acc_h = None; n_acc = 0
    cm_v = cm_h = None; n_cm = 0
    for t in range(n_sweeps):
        Fh = v @ W
        ah = (Fh + bh[None]) * gh[None] + sh_[None]
        p, L = chain.p_and_L(ah)
        h_new = torch.where(torch.rand(ah.shape, generator=g, device=dev, dtype=torch.float64) < p, 1.0, -1.0).double()
        dh = h_new - h
        sh.append(0.5 * (dh * L).sum(1)); lh.append(0.5 * L1 * (dh * ah).sum(1))
        dEh.append(-(Fh * dh).sum(1) - dh @ bh)
        fh.append((dh != 0).double().mean(1))
        Fv = h_new @ W.T
        av = (Fv + av_[None]) * gv[None] + sv_[None]
        p, L = chain.p_and_L(av)
        v_new = torch.where(torch.rand(av.shape, generator=g, device=dev, dtype=torch.float64) < p, 1.0, -1.0).double()
        dv = v_new - v
        sv.append(0.5 * (dv * L).sum(1)); lv.append(0.5 * L1 * (dv * av).sum(1))
        dEv.append(-(Fv * dv).sum(1) - dv @ av_)
        fv.append((dv != 0).double().mean(1))
        h, v = h_new, v_new
        if dv_ is not None:
            mv.append(v @ dv_)
        if dh_ is not None:
            mh.append(h @ dh_)
        if accumulate_from is not None and t >= accumulate_from:
            if acc_vh is None:
                acc_vh = torch.zeros_like(W); acc_v = torch.zeros(v.shape[1], dtype=torch.float64, device=dev); acc_h = torch.zeros(h.shape[1], dtype=torch.float64, device=dev)
            acc_vh += v.T @ h; acc_v += v.sum(0); acc_h += h.sum(0); n_acc += B
        if chain_means_from is not None and t >= chain_means_from:
            if cm_v is None:
                cm_v = torch.zeros_like(v); cm_h = torch.zeros_like(h)
            cm_v += v; cm_h += h; n_cm += 1
    import numpy as np
    st = lambda xs: torch.stack(xs).cpu().numpy() if xs else np.zeros((n_sweeps, B, 0))
    rec = Q.ChainRecord(mv=st(mv), mh=st(mh), sig_h=st(sh), sig_v=st(sv), lin_h=st(lh), lin_v=st(lv), dE_h=st(dEh), dE_v=st(dEv), flip_h=st(fh),
                        flip_v=st(fv), v=v.cpu(), h=h.cpu())
    if n_acc:
        rec.vh = (acc_vh / n_acc).cpu(); rec.v_mean = (acc_v / n_acc).cpu(); rec.h_mean = (acc_h / n_acc).cpu()
    if n_cm:
        rec.v_cmean = (cm_v / n_cm).cpu(); rec.h_cmean = (cm_h / n_cm).cpu()
    return rec


def install():
    import os
    rkm.ProbitRBM = LogitRBM
    Q.chain_of = chain_of
    if os.environ.get("E4LOG_GPU") == "1":
        Q.run_chain = run_chain_gpu
