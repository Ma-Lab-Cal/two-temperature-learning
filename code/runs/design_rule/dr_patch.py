"""Task e4-design-rule: per-layer comparator noise for the circuit (rkm.TwinRKM, binarized form).

The landed circuit has one inverse temperature beta (0.1) for both layers: sigma_t,h = (v0/2)/sqrt(beta N_v), sigma_t,v = (v0/2)/sqrt(beta N_h).
rkm.RKMConfig already carries beta_h and beta_v for the TwinRKM comparators. What is missing in the sampled-chain readers (CircuitChain, the
effective coupling of the collapse scout) is the per-layer beta; this module adds it without touching the landed files:
  * C.make_rkm is wrapped: the model it builds gets cfg.beta_h, cfg.beta_v from DR (set by the driver before the row is built);
  * Q.chain_of returns CircuitChain2 (gain_h = sqrt(beta_h N_v)/M_h, gain_v = sqrt(beta_v N_h)/M_v) for such a model;
  * C.effective_coupling uses J = sqrt(2 beta_h N_v / pi) W / M_h, J' = sqrt(2 beta_v N_h / pi) W / M_v.
With beta_h = beta_v = beta_paper every one of them is bit for bit the landed function.
"""
from __future__ import annotations
import math
import torch
from clln_edges import rkm
from clln_edges import rkm_noneq as Q
from experiments import e4_rkm_collapse as C

DR = dict(beta_h=None, beta_v=None)


class CircuitChain2(Q.CircuitChain):
    def __init__(self, W, a=None, b=None, beta_h=0.1, beta_v=0.1, g_leak=1e-4):
        super().__init__(W, a, b, beta=math.sqrt(beta_h * beta_v), g_leak=g_leak); self.beta_h, self.beta_v = float(beta_h), float(beta_v)

    def gain_h(self):
        return math.sqrt(self.beta_h * self.n_v) / self.M_h()

    def gain_v(self):
        return math.sqrt(self.beta_v * self.n_h) / self.M_v()


_make_rkm = C.make_rkm
_chain_of = Q.chain_of
_effc = C.effective_coupling


def make_rkm(n_v, n_h, seed, device, setting):
    m = _make_rkm(n_v, n_h, seed, device, setting)
    if DR["beta_h"] is not None:
        m.cfg.beta_h = float(DR["beta_h"]); m.cfg.beta_v = float(DR["beta_v"])
    return m


def chain_of(model, beta_paper=0.1):
    if isinstance(model, rkm.TwinRKM) and (model.cfg.beta_h is not None or model.cfg.beta_v is not None) and getattr(model, "t_q_h", None) is None:
        return CircuitChain2(model.W, model.a, model.b, beta_h=model.beta_of("h"), beta_v=model.beta_of("v"), g_leak=model.cfg.g_leak)
    return _chain_of(model, beta_paper)


def effective_coupling(model, U, k, is_rbm, beta_paper):
    if (not is_rbm) and isinstance(model, rkm.TwinRKM) and (model.cfg.beta_h is not None or model.cfg.beta_v is not None):
        W = model.W.detach().double(); n_v, n_h = W.shape
        Mh = W.abs().sum(0) + model.b.abs() + model.cfg.g_leak; Mv = W.abs().sum(1) + model.a.abs() + model.cfg.g_leak
        J = math.sqrt(2 * model.beta_of("h") * n_v / math.pi) * W / Mh[None, :]
        Jp = math.sqrt(2 * model.beta_of("v") * n_h / math.pi) * W / Mv[:, None]
        G = (Jp @ J.T).cpu().numpy()
        return [math.sqrt(max(float(U[:, a] @ G @ U[:, a]), 0.0)) for a in range(k)]
    return _effc(model, U, k, is_rbm, beta_paper)


def install(beta_h=None, beta_v=None):
    """Call AFTER pred_train.install() / htc_train.install() (they rebind Q.chain_of)."""
    DR["beta_h"], DR["beta_v"] = beta_h, beta_v
    C.make_rkm = make_rkm; Q.chain_of = chain_of; C.effective_coupling = effective_coupling
