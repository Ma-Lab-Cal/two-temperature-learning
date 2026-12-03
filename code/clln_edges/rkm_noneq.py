"""The non-equilibrium character of the binarized Kirchhoff machine (task clln-e4-rkm-noneq, RESEARCH_PLAN.md effort 4 Q4 / E-F).

The chain. Every machine of the RKM thread is an alternating block-Gibbs chain on +-1 spins, v (N_v) then h (N_h), whose half steps
draw each node of one layer independently from a closed-form conditional P(s = +1 | a) = link(a), a the node's LINK ARGUMENT:
  logistic (the RBM, `LogisticChain`):   link(a) = sigmoid(2 a),  a_j = beta_h (v W + b)_j,  a_i = beta_v (W h + a)_i;  L(a) := ln P(+|a)/P(-|a) = 2 a
  probit (the matched RBM, `ProbitChain`): link(a) = Phi(a),      a_j = g_h (v W + b)_j,     a_i = g_v (W h + a)_i;      L(a) = ln Phi(a) - ln Phi(-a)
  the circuit (`CircuitChain`): the probit with the conductance-normalized field, a_j = sqrt(beta N_v) (v W + b)_j / M_j, M_j = sum_i |w_ij| + |b_j| + g_l,
      and a_i = sqrt(beta N_h) (W h + a)_i / M_i (derivation: results/e4_rkm_disorder/derivation.md; equal to TwinRKM.binarize(TwinRKM.relax_*) in law, tested).
A machine is in EQUILIBRIUM (the half-step kernels reversible with respect to one joint pi) iff its two conditionals are the conditionals of one
joint distribution; the logistic chain with beta_h = beta_v is (pi = exp(-E)/Z, E = -v W h - a v - b h), every other machine here is not.

The periodic steady state. The chain alternates between two joints: pi_A(v, h) = pi_v(v) P_h(h | v) after the hidden half step and pi_B(v, h) =
pi_h(h) P_v(v | h) after the visible one (pi_v, pi_h the stationary marginals, shared by both). pi_A = pi_B iff the machine is in equilibrium.

Entropy production (Part 0 (i)). With the time-reversed protocol (the half steps in the reversed order), the log ratio of a sweep's forward path
probability to its reverse is  [ln pi_B(s_0) - ln pi_B(s_1)] + [ln P_h(h'|v) - ln P_h(h|v)] + [ln P_v(v'|h') - ln P_v(v|h')]; the first bracket averages
to zero over the periodic steady state, so the entropy production per sweep is
    sigma = < ln P_h(h'|v) - ln P_h(h|v) >  +  < ln P_v(v'|h') - ln P_v(v|h') >        (nats per sweep, the brief's medium entropy production),
and in closed form over the exact stationary state  sigma = KL(pi_A || pi_B) + KL(pi_B || pi_A) (the Jeffreys divergence of the two phases; derived
in `exact_stationary`, where both forms are computed and compared). Per half step  ln P(s'|a) - ln P(s|a) = (1/2) sum_j (s'_j - s_j) L(a_j); the
LINEARIZED part replaces L(a) by L'(0) a (exact for the logistic, L'(0) = 2 sqrt(2/pi) = 1.596 for the probit) and is the two-temperature part of
a probit machine's entropy production; the rest is the comparator nonlinearity's. For the logistic chain sigma = (beta_v - beta_h) <Delta E_h>
exactly, Delta E_h the energy change of the hidden half step (the heat the hidden reservoir delivers per sweep).

Currents and the Boltzmann fit (Part 0 (ii), small instances): `exact_stationary` enumerates the joint, builds pi_A, pi_B, the half-step net currents
J(x -> x') = pi(x) P(x -> x') - pi(x') P(x' -> x), their total magnitude, the total variation |pi_A - pi_B| and the maximum-likelihood fit of the
bipartite Boltzmann family (W, a, b; beta absorbed) to pi_B and pi_A with the Kullback-Leibler distance KL(pi || p*) = H(p*) - H(pi) (the
exponential family's Pythagorean identity, also computed directly).

Fluctuation-dissipation per layer (Part 0 (iii)): a static field eps along a unit direction d on ONE layer shifts that layer's pre-gain field,
(v W + b)_j -> (v W + b)_j + eps d_j (in the units of W: siemens for the circuit and the matched RBM, dimensionless for the RBMs; the circuit's
M unchanged, a current injection), the energy E -> E - eps (d . s); the response R = d<d . s>/d eps by the central difference at +-eps on
common random numbers, the fluctuation chi = var(d . s) (the paramagnet 1), T_eff = chi / R, equal to 1 / beta_layer in equilibrium (the ordinary RBM:
1 on both layers). The dimensionless reading T_eff x beta_lin(layer), beta_lin the layer's linearized inverse temperature (beta for the logistic,
sqrt(2/pi) g for the probit, sqrt(2/pi) sqrt(beta N_other) / <M> for the circuit), is 1 for a layer that sits at its own temperature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

Tensor = torch.Tensor
L1_PROBIT = 2.0 * math.sqrt(2.0 / math.pi)        # L'(0) of the probit link: ln Phi(a) - ln Phi(-a) = L1 a + O(a^3)
SQRT2 = math.sqrt(2.0)


def log_ndtr(a: Tensor) -> Tensor:
    return torch.special.log_ndtr(a)


# ---------------------------------------------------------------------------------------------------------------------
# the chains
# ---------------------------------------------------------------------------------------------------------------------
class Chain:
    """Base: a bipartite block-Gibbs chain on +-1 spins with closed-form conditionals. Subclasses set the link and the gains.
    W (N_v, N_h), a (N_v), b (N_h) in the machine's own units; field_v (N_v) and field_h (N_h) the static FDR fields (pre-gain, W units)."""
    link = "logistic"

    def __init__(self, W: Tensor, a: Optional[Tensor] = None, b: Optional[Tensor] = None):
        self.W = W.detach().double()
        self.n_v, self.n_h = self.W.shape
        self.a = (a.detach().double() if a is not None else torch.zeros(self.n_v, dtype=torch.float64))
        self.b = (b.detach().double() if b is not None else torch.zeros(self.n_h, dtype=torch.float64))
        self.field_v = torch.zeros(self.n_v, dtype=torch.float64); self.field_h = torch.zeros(self.n_h, dtype=torch.float64)
        # post-gain argument shifts: a quenched comparator offset t_q (volts) is the shift -t_q / sigma_t of the link argument (the disorder scout's
        # TwinRKM.binarize with an offset: sign(z - t - t_q)); zero on every machine unless set
        self.shift_v = torch.zeros(self.n_v, dtype=torch.float64); self.shift_h = torch.zeros(self.n_h, dtype=torch.float64)

    # pre-gain fields (W units)
    def pre_h(self, v: Tensor) -> Tensor:
        return v @ self.W + self.b[None] + self.field_h[None]

    def pre_v(self, h: Tensor) -> Tensor:
        return h @ self.W.T + self.a[None] + self.field_v[None]

    # gains: the link argument is gain x pre-gain field (per node)
    def gain_h(self) -> Tensor:
        raise NotImplementedError

    def gain_v(self) -> Tensor:
        raise NotImplementedError

    def arg_h(self, v: Tensor) -> Tensor:
        return self.pre_h(v) * self.gain_h()[None] + self.shift_h[None]

    def arg_v(self, h: Tensor) -> Tensor:
        return self.pre_v(h) * self.gain_v()[None] + self.shift_v[None]

    # the link
    def log_link(self, s: Tensor, a: Tensor) -> Tensor:
        """ln P(s | a) elementwise."""
        if self.link == "logistic":
            return torch.nn.functional.logsigmoid(2.0 * s * a)
        return log_ndtr(s * a)

    def L(self, a: Tensor) -> Tensor:
        """ln P(+|a) - ln P(-|a)."""
        if self.link == "logistic":
            return 2.0 * a
        return log_ndtr(a) - log_ndtr(-a)

    @property
    def L1(self) -> float:
        return 2.0 if self.link == "logistic" else L1_PROBIT

    def p_plus(self, a: Tensor) -> Tensor:
        if self.link == "logistic":
            return torch.sigmoid(2.0 * a)
        return 0.5 * (1.0 + torch.erf(a / SQRT2))

    def mean_spin(self, a: Tensor) -> Tensor:
        """<s | a> = 2 P(+|a) - 1."""
        if self.link == "logistic":
            return torch.tanh(a)
        return torch.erf(a / SQRT2)

    def p_and_L(self, a: Tensor) -> Tuple[Tensor, Tensor]:
        """(P(+|a), L(a)) in one pass: logistic L = 2 a; probit through one erf, m = erf(a / sqrt 2), P(+) = (1 + m) / 2, L = log1p(m) - log1p(-m),
        with log_ndtr on the elements where |a| > 5 (m rounds to +-1 there)."""
        if self.link == "logistic":
            return torch.sigmoid(2.0 * a), 2.0 * a
        m = torch.erf(a / SQRT2)
        L = torch.log1p(m) - torch.log1p(-m)
        big = a.abs() > 5.0
        if bool(big.any()):
            ab = a[big]; L[big] = log_ndtr(ab) - log_ndtr(-ab)
        return 0.5 * (1.0 + m), L

    # log conditionals of whole layers
    def logp_h(self, v: Tensor, h: Tensor) -> Tensor:
        return self.log_link(h, self.arg_h(v)).sum(1)

    def logp_v(self, h: Tensor, v: Tensor) -> Tensor:
        return self.log_link(v, self.arg_v(h)).sum(1)

    # sampling by a uniform stream (common random numbers across field values)
    def sample_from_arg(self, a: Tensor, gen: torch.Generator) -> Tensor:
        u = torch.rand(a.shape, generator=gen, dtype=torch.float64)
        one = torch.ones_like(a)
        return torch.where(u < self.p_plus(a), one, -one)

    def sample_h(self, v: Tensor, gen: torch.Generator) -> Tensor:
        return self.sample_from_arg(self.arg_h(v), gen)

    def sample_v(self, h: Tensor, gen: torch.Generator) -> Tensor:
        return self.sample_from_arg(self.arg_v(h), gen)

    # the energy in W units (the bilinear family's energy, E = -v W h - a v - b h; the FDR field enters as -eps d . s)
    def energy(self, v: Tensor, h: Tensor) -> Tensor:
        return -((v @ self.W) * h).sum(1) - v @ (self.a + self.field_v) - h @ (self.b + self.field_h)

    # the linearized inverse temperatures per layer (the coefficient of the pre-gain field in L / 2)
    def beta_lin_h(self) -> Tensor:
        return 0.5 * self.L1 * self.gain_h()

    def beta_lin_v(self) -> Tensor:
        return 0.5 * self.L1 * self.gain_v()


class LogisticChain(Chain):
    """The +-1 RBM's chain at per-layer inverse temperatures (beta_h on the hidden conditional, beta_v on the visible); beta_h = beta_v = 1 is
    `rkm.BinaryRBM.gibbs` in law (the ordinary RBM, equilibrium); unequal betas the two-temperature logistic RBM."""
    link = "logistic"

    def __init__(self, W, a=None, b=None, beta_h: float = 1.0, beta_v: float = 1.0):
        super().__init__(W, a, b); self.beta_h, self.beta_v = float(beta_h), float(beta_v)

    def gain_h(self):
        return torch.full((self.n_h,), self.beta_h, dtype=torch.float64)

    def gain_v(self):
        return torch.full((self.n_v,), self.beta_v, dtype=torch.float64)


class ProbitChain(Chain):
    """The matched RBM's chain (`rkm.ProbitRBM` in law): the probit with frozen per-layer gains g_h = sqrt(beta N_v) / c_h, g_v = sqrt(beta N_h) / c_v."""
    link = "probit"

    def __init__(self, W, a=None, b=None, g_h: float = 1.0, g_v: float = 1.0):
        super().__init__(W, a, b); self.g_h, self.g_v = float(g_h), float(g_v)

    def gain_h(self):
        return torch.full((self.n_h,), self.g_h, dtype=torch.float64)

    def gain_v(self):
        return torch.full((self.n_v,), self.g_v, dtype=torch.float64)


class CircuitChain(Chain):
    """The binarized circuit's chain (`rkm.TwinRKM`, linear law, binarized form, in law): the probit on the conductance-normalized field,
    gain_h,j = sqrt(beta N_v) / M_j, M_j = sum_i |w_ij| + |b_j| + g_leak; gain_v,i = sqrt(beta N_h) / M_i. The FDR field leaves M unchanged."""
    link = "probit"

    def __init__(self, W, a=None, b=None, beta: float = 0.1, g_leak: float = 1e-4):
        super().__init__(W, a, b); self.beta, self.g_leak = float(beta), float(g_leak)

    def M_h(self) -> Tensor:
        return self.W.abs().sum(0) + self.b.abs() + self.g_leak

    def M_v(self) -> Tensor:
        return self.W.abs().sum(1) + self.a.abs() + self.g_leak

    def gain_h(self):
        return math.sqrt(self.beta * self.n_v) / self.M_h()

    def gain_v(self):
        return math.sqrt(self.beta * self.n_h) / self.M_v()


def chain_of(model, beta_paper: float = 0.1):
    """The Chain view of a trained RKM-thread model: TwinRKM (binarized, linear law) -> CircuitChain in SPIN units (W, a, b as stored; the
    circuit's x = +-v0/2 states map to s = x / (v0/2) and the comparator law is scale-free), BinaryRBM -> LogisticChain(1, 1), ProbitRBM -> ProbitChain."""
    from clln_edges import rkm
    if isinstance(model, rkm.TwinRKM):
        ch = CircuitChain(model.W, model.a, model.b, beta=model.cfg.beta_paper, g_leak=model.cfg.g_leak)
        if getattr(model, "t_q_h", None) is not None:
            ch.shift_h = -(model.t_q_h.detach().double().cpu() / model.sigma_t(model.cfg.n_v))
        if getattr(model, "t_q_v", None) is not None:
            ch.shift_v = -(model.t_q_v.detach().double().cpu() / model.sigma_t(model.cfg.n_h))
        return ch
    if isinstance(model, rkm.ProbitRBM):
        return ProbitChain(model.W, model.a, model.b, g_h=model.g_h, g_v=model.g_v)
    if isinstance(model, rkm.BinaryRBM):
        return LogisticChain(model.W, model.a, model.b, 1.0, 1.0)
    raise TypeError(type(model))


# ---------------------------------------------------------------------------------------------------------------------
# the sampled chain with the entropy-production bookkeeping
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class ChainRecord:
    mv: np.ndarray          # (T, B, k) the visible projections d . v along the tracked directions (no 1/N: the paramagnet's variance is 1)
    mh: np.ndarray          # (T, B, k) the hidden projections
    sig_h: np.ndarray       # (T, B) ln P(h'|v) - ln P(h|v) per sweep
    sig_v: np.ndarray       # (T, B) ln P(v'|h') - ln P(v|h')
    lin_h: np.ndarray       # (T, B) the linearized parts
    lin_v: np.ndarray
    dE_h: np.ndarray        # (T, B) E(v, h') - E(v, h)
    dE_v: np.ndarray        # (T, B) E(v', h') - E(v, h')
    flip_h: np.ndarray      # (T, B) the fraction of hidden spins that flipped in the half step
    flip_v: np.ndarray
    v: Tensor               # final states
    h: Tensor
    vh: Optional[Tensor] = None     # task clln-e4-rkm-dissipation: the model moment <v h^T> (N_v, N_h) over the sweeps from `accumulate_from` (None unless asked)
    v_mean: Optional[Tensor] = None # <v> and <h> over the same sweeps
    h_mean: Optional[Tensor] = None
    v_cmean: Optional[Tensor] = None  # task clln-e4-rkm-mnist-law: the per-chain time means (B, N_v), (B, N_h) over the sweeps from `chain_means_from` (None unless asked)
    h_cmean: Optional[Tensor] = None


def run_chain(chain: Chain, v0: Tensor, n_sweeps: int, gen: torch.Generator, dirs_v: Optional[Tensor] = None, dirs_h: Optional[Tensor] = None,
              h0: Optional[Tensor] = None, accumulate_from: Optional[int] = None, chain_means_from: Optional[int] = None) -> ChainRecord:
    """n_sweeps block-Gibbs sweeps (hidden then visible) from the visible states v0 (B, N_v), the hidden state h0 (a sample from P(h | v0) when None),
    recording the projections and the per-sweep half-step log ratios: ln P(s'|a) - ln P(s|a) = (1/2) sum (s' - s) L(a) with one erf per half step and two
    matmuls per sweep (the energies from the same fields). The uniform stream is one draw of (B, N_h) then (B, N_v) per sweep, so two chains with the
    same generator seed and the same shapes share their random numbers (the FDR's common random numbers). With `accumulate_from` = t0 the record also
    carries the model moments <v h^T>, <v>, <h> averaged over the chains and the sweeps t >= t0 (the state after each full sweep; task clln-e4-rkm-dissipation's
    moment-matching error), accumulated in place with no (T, N_v, N_h) temporary; the random stream is unchanged. With `chain_means_from` = t0 the
    record carries the PER-CHAIN time means <v>_c and <h>_c over the sweeps t >= t0 (task clln-e4-rkm-mnist-law: the ordered energy of every singular
    pair and the exact frozen fraction of each layer from the chains' states, with no (T, B, N) temporary); the random stream is unchanged."""
    v = v0.double(); B = v.shape[0]
    W = chain.W; gh = chain.gain_h(); gv = chain.gain_v(); L1 = chain.L1
    bh = chain.b + chain.field_h; av_ = chain.a + chain.field_v; sh_ = chain.shift_h; sv_ = chain.shift_v
    h = chain.sample_h(v, gen) if h0 is None else h0.double()
    mv, mh, sh, sv, lh, lv, dEh, dEv, fh, fv = [], [], [], [], [], [], [], [], [], []
    acc_vh = acc_v = acc_h = None; n_acc = 0
    cm_v = cm_h = None; n_cm = 0
    for t in range(n_sweeps):
        Fh = v @ W                                                   # (B, N_h) the hidden pre-gain field without the bias
        ah = (Fh + bh[None]) * gh[None] + sh_[None]
        p, L = chain.p_and_L(ah)
        u = torch.rand(ah.shape, generator=gen, dtype=torch.float64)
        h_new = torch.where(u < p, 1.0, -1.0).double()
        dh = h_new - h
        sh.append(0.5 * (dh * L).sum(1)); lh.append(0.5 * L1 * (dh * ah).sum(1))
        dEh.append(-(Fh * dh).sum(1) - dh @ bh)                      # E(v, h') - E(v, h)
        fh.append((dh != 0).double().mean(1))
        Fv = h_new @ W.T                                             # (B, N_v)
        av = (Fv + av_[None]) * gv[None] + sv_[None]
        p, L = chain.p_and_L(av)
        u = torch.rand(av.shape, generator=gen, dtype=torch.float64)
        v_new = torch.where(u < p, 1.0, -1.0).double()
        dv = v_new - v
        sv.append(0.5 * (dv * L).sum(1)); lv.append(0.5 * L1 * (dv * av).sum(1))
        dEv.append(-(Fv * dv).sum(1) - dv @ av_)                     # E(v', h') - E(v, h')
        fv.append((dv != 0).double().mean(1))
        h, v = h_new, v_new
        if dirs_v is not None:
            mv.append(v @ dirs_v)
        if dirs_h is not None:
            mh.append(h @ dirs_h)
        if accumulate_from is not None and t >= accumulate_from:
            if acc_vh is None:
                acc_vh = torch.zeros_like(W); acc_v = torch.zeros(v.shape[1], dtype=torch.float64); acc_h = torch.zeros(h.shape[1], dtype=torch.float64)
            acc_vh += v.T @ h; acc_v += v.sum(0); acc_h += h.sum(0); n_acc += B
        if chain_means_from is not None and t >= chain_means_from:
            if cm_v is None:
                cm_v = torch.zeros_like(v); cm_h = torch.zeros_like(h)
            cm_v += v; cm_h += h; n_cm += 1
    st = lambda xs: torch.stack(xs).numpy() if xs else np.zeros((n_sweeps, B, 0))
    rec = ChainRecord(mv=st(mv), mh=st(mh), sig_h=st(sh), sig_v=st(sv), lin_h=st(lh), lin_v=st(lv), dE_h=st(dEh), dE_v=st(dEv), flip_h=st(fh), flip_v=st(fv), v=v, h=h)
    if n_acc:
        rec.vh = acc_vh / n_acc; rec.v_mean = acc_v / n_acc; rec.h_mean = acc_h / n_acc
    if n_cm:
        rec.v_cmean = cm_v / n_cm; rec.h_cmean = cm_h / n_cm
    return rec


def entropy_summary(rec: ChainRecord, burn: int, n_spins: int) -> Dict[str, float]:
    """The entropy production per sweep from a chain record after `burn` sweeps: the raw mean, the control-variate estimate (the total energy change
    per sweep has mean zero in the steady state; its regression coefficient fitted on the chain means), both halves, the linearized part, the
    heat <Delta E_h>; standard errors over the independent chains (the per-chain time averages)."""
    def cm(x):                       # per-chain time averages (B,)
        return x[burn:].mean(0)
    sig = cm(rec.sig_h + rec.sig_v); lin = cm(rec.lin_h + rec.lin_v); dE = cm(rec.dE_h + rec.dE_v); dEh = cm(rec.dE_h)
    B = sig.size
    se = lambda x: float(x.std(ddof=1) / math.sqrt(B)) if B > 1 else float("nan")
    c = float(np.cov(sig, dE)[0, 1] / max(np.var(dE, ddof=1), 1e-300)) if B > 1 and np.var(dE, ddof=1) > 0 else 0.0
    sig_cv = sig - c * dE
    lin_cv = lin - (float(np.cov(lin, dE)[0, 1] / max(np.var(dE, ddof=1), 1e-300)) if B > 1 and np.var(dE, ddof=1) > 0 else 0.0) * dE
    out = dict(sigma=float(sig.mean()), sigma_se=se(sig), sigma_cv=float(sig_cv.mean()), sigma_cv_se=se(sig_cv), cv_coef=c,
               sigma_h=float(cm(rec.sig_h).mean()), sigma_v=float(cm(rec.sig_v).mean()), sigma_lin=float(lin.mean()), sigma_lin_se=se(lin),
               sigma_lin_cv=float(lin_cv.mean()), dE_h=float(dEh.mean()), dE_h_se=se(dEh), dE_total=float(dE.mean()), n_spins=int(n_spins))
    out["sigma_per_spin"] = out["sigma_cv"] / n_spins; out["sigma_per_spin_se"] = out["sigma_cv_se"] / n_spins
    out["sigma_nl_cv"] = out["sigma_cv"] - out["sigma_lin_cv"]
    if rec.flip_h.size:
        out["flip_h"] = float(rec.flip_h[burn:].mean()); out["flip_v"] = float(rec.flip_v[burn:].mean())
    return out


def flips_per_sweep(summary: Dict[str, float], n_v: int, n_h: int) -> float:
    """The mean number of spin flips per sweep from a summary's flip fractions."""
    return summary["flip_h"] * n_h + summary["flip_v"] * n_v


def layer_moments(M: np.ndarray, burn: int) -> Dict[str, np.ndarray]:
    """chi = var(d . s) (the paramagnet 1), |m|, the mean, the Binder ratio and the connected chiabs along each tracked direction, over chains and sweeps."""
    F = M[burn:].reshape(-1, M.shape[-1])
    m2 = (F ** 2).mean(0); m4 = (F ** 4).mean(0); mabs = np.abs(F).mean(0); mm = F.mean(0)
    return dict(chi=F.var(0), mabs=mabs, mmean=mm, m2=m2, m4=m4, binder=m4 / np.maximum(m2 * m2, 1e-300), chiabs=m2 - mabs * mabs)


# ---------------------------------------------------------------------------------------------------------------------
# the fluctuation-dissipation temperature per layer
# ---------------------------------------------------------------------------------------------------------------------
def fdr_layer(chain: Chain, layer: str, d: Tensor, eps: float, v0: Tensor, n_sweeps: int, seed: int, burn: int, multipliers=(1.0, 2.0), M0: Optional[np.ndarray] = None) -> Dict[str, float]:
    """T_eff of one layer along the unit direction d: chains at the fields +-m eps (m in multipliers) on common random numbers, the response from the
    central difference at each m, the fluctuation var(d . s) from the unperturbed chain (the same seed). The field is in W units on the pre-gain field.
    Returns chi, the responses, T_eff at the smallest m, the linearity ratio R(2 eps) / R(eps) and the paired standard errors. M0 (T', B): the unperturbed
    projections after burn-in from a chain run with the same seed and v0 (the chi chain), which saves the zero-field run."""
    assert layer in ("v", "h")
    dd = d.double().reshape(-1, 1)
    save = (chain.field_v.clone(), chain.field_h.clone())

    def proj_mean(field_value):
        if layer == "v":
            chain.field_v = save[0] + field_value * dd[:, 0]
        else:
            chain.field_h = save[1] + field_value * dd[:, 0]
        gen = torch.Generator().manual_seed(seed)
        rec = run_chain(chain, v0, n_sweeps, gen, dirs_v=dd if layer == "v" else None, dirs_h=dd if layer == "h" else None)
        chain.field_v, chain.field_h = save[0].clone(), save[1].clone()
        M = rec.mv if layer == "v" else rec.mh
        return M[burn:, :, 0]                      # (T', B)
    M0 = proj_mean(0.0) if M0 is None else np.asarray(M0)
    chi = float(M0.var()); B = M0.shape[1]
    chi_within = float(M0.var(0).mean())            # the within-chain fluctuation (an ordered, bimodal state: the chains do not switch modes on the window)
    out = dict(chi=chi, chi_within=chi_within, eps=eps, layer=layer, mean=float(M0.mean()), mabs=float(np.abs(M0.mean(0)).mean()))
    for m in multipliers:
        Mp = proj_mean(m * eps); Mm = proj_mean(-m * eps)
        diff = (Mp.mean(0) - Mm.mean(0)) / (2 * m * eps)        # per-chain responses (paired by the common random numbers)
        R = float(diff.mean()); R_se = float(diff.std(ddof=1) / math.sqrt(B)) if B > 1 else float("nan")
        tag = "" if m == multipliers[0] else f"_x{m:g}"
        out[f"R{tag}"] = R; out[f"R{tag}_se"] = R_se
        out[f"shift{tag}"] = float((Mp.mean() - Mm.mean()) / 2)
    R = out["R"]
    out["T_eff"] = chi / R if R != 0 else float("nan")
    out["T_eff_se"] = abs(out["T_eff"]) * out["R_se"] / abs(R) if R != 0 else float("nan")
    out["T_eff_within"] = chi_within / R if R != 0 else float("nan")
    out["T_eff_within_se"] = abs(out["T_eff_within"]) * out["R_se"] / abs(R) if R != 0 else float("nan")
    if len(multipliers) > 1:
        m2 = multipliers[1]; out["linearity"] = out[f"R_x{m2:g}"] / R if R != 0 else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# exact small instances
# ---------------------------------------------------------------------------------------------------------------------
def all_states(n: int) -> Tensor:
    idx = torch.arange(2 ** n)
    bits = ((idx[:, None] >> torch.arange(n)[None]) & 1).double()
    return 2 * bits - 1


def stationary_of(T: np.ndarray) -> np.ndarray:
    """The stationary distribution of a row-stochastic matrix by a direct solve of pi (T - I) = 0 with sum pi = 1 (one equation replaced by the
    normalization), then one refinement step; a power iteration stops early on a slowly mixing (ordered, bimodal) chain, the direct solve does not."""
    n = T.shape[0]
    A = (T.T - np.eye(n)); A[-1, :] = 1.0
    rhs = np.zeros(n); rhs[-1] = 1.0
    p = np.linalg.solve(A, rhs)
    p = np.clip(p, 0.0, None); p = p / p.sum()
    resid = float(np.abs(p @ T - p).sum())
    if resid > 1e-10:
        w, V = np.linalg.eig(T.T)
        i = int(np.argmin(np.abs(w - 1.0))); q = np.real(V[:, i]); q = np.clip(q / q.sum(), 0.0, None); q = q / q.sum()
        if float(np.abs(q @ T - q).sum()) < resid:
            p = q
    return p


def half_step_current(pi_start: np.ndarray, P: np.ndarray, pi_cond: np.ndarray, axis: int = 1) -> float:
    """The total magnitude (1/2) sum |J| of the net currents of one half step, exactly, in O(n log n) per conditioning state. pi_start (n_c, n) the joint
    at the start of the half step with the CONDITIONING layer's state along axis 0 and the updated layer's along axis 1, P (n_c, n) the conditional
    P(s' | c), pi_cond (n_c,) the conditioning marginal. For a fixed c, J(s -> s') = pi_start(c, s) P(s' | c) - pi_start(c, s') P(s | c) = P(s|c) P(s'|c)
    [r(s) - r(s')] with r(s) = pi_start(c, s) / P(s | c), so sum_{s, s'} |J| = sum_{s, s'} p_s p_s' |r_s - r_s'| = 2 sum_i p_i (r_i F_i - S_i) over the states
    sorted by r (F_i, S_i the partial sums of p and p r below i); the half for unordered pairs makes it the total current."""
    tot = 0.0
    for c in range(pi_start.shape[0]):
        p = P[c]; q = pi_start[c]
        ok = p > 0
        p = p[ok]; r = q[ok] / p
        o = np.argsort(r); p = p[o]; r = r[o]
        F = np.concatenate([[0.0], np.cumsum(p)[:-1]]); S = np.concatenate([[0.0], np.cumsum(p * r)[:-1]])
        tot += 2.0 * float(np.sum(p * (r * F - S)))
    return 0.5 * tot


def half_step_current_bruteforce(pi_start: np.ndarray, P: np.ndarray) -> float:
    """The same by the explicit pair sum (small instances, the test of half_step_current)."""
    tot = 0.0
    for c in range(pi_start.shape[0]):
        A = pi_start[c][:, None] * P[c][None, :] - pi_start[c][None, :] * P[c][:, None]
        tot += float(np.abs(A).sum())
    return 0.5 * tot


def exact_stationary(chain: Chain, currents: bool = True, fit: bool = True) -> Dict[str, object]:
    """The exact periodic steady state of a small chain (N_v + N_h up to about 20): the half-step conditionals over all states, the stationary marginals,
    pi_A and pi_B, the total variation between them, the entropy production per sweep in both forms (the half-step average and the Jeffreys divergence),
    its two halves and its linearized part, the total magnitude of the half-step net currents, the entropies, and the maximum-likelihood bipartite
    Boltzmann fit to pi_B and to pi_A with the KL distances. Arrays over (2^N_v, 2^N_h)."""
    Sv = all_states(chain.n_v); Sh = all_states(chain.n_h)
    nv, nh = Sv.shape[0], Sh.shape[0]
    # log P_h[v, h'] = sum_j ln P(h'_j | a_j(v)): (nv, nh) through the per-node log links
    ah = chain.arg_h(Sv)                                              # (nv, N_h)
    lp_plus_h = chain.log_link(torch.ones_like(ah), ah); lp_minus_h = chain.log_link(-torch.ones_like(ah), ah)
    Hb = (Sh > 0).double()                                            # (nh, N_h)
    logPh = lp_plus_h @ Hb.T + lp_minus_h @ (1 - Hb).T                # (nv, nh)
    av = chain.arg_v(Sh)                                              # (nh, N_v)
    lp_plus_v = chain.log_link(torch.ones_like(av), av); lp_minus_v = chain.log_link(-torch.ones_like(av), av)
    Vb = (Sv > 0).double()
    logPv = lp_plus_v @ Vb.T + lp_minus_v @ (1 - Vb).T                # (nh, nv)
    Ph = logPh.exp().numpy(); Pv = logPv.exp().numpy()
    # the stationary marginals through the smaller layer's chain
    if nv <= nh:
        Tvv = Ph @ Pv; pi_v = stationary_of(Tvv); pi_h = pi_v @ Ph
    else:
        Thh = Pv @ Ph; pi_h = stationary_of(Thh); pi_v = pi_h @ Pv
    piA = pi_v[:, None] * Ph                                          # (nv, nh) after the hidden step
    piB = (pi_h[:, None] * Pv).T                                      # (nv, nh) after the visible step
    LPh = logPh.numpy(); LPv = logPv.numpy().T                        # LPv[v, h] = ln P_v(v | h)
    tv = 0.5 * float(np.abs(piA - piB).sum())
    with np.errstate(divide="ignore", invalid="ignore"):
        H_A = -float(np.sum(piA * np.log(np.where(piA > 0, piA, 1.0)))); H_B = -float(np.sum(piB * np.log(np.where(piB > 0, piB, 1.0))))
        kl_AB = float(np.sum(piA * (np.log(np.where(piA > 0, piA, 1.0)) - np.log(np.where(piB > 0, piB, 1.0)))))
        kl_BA = float(np.sum(piB * (np.log(np.where(piB > 0, piB, 1.0)) - np.log(np.where(piA > 0, piA, 1.0)))))
    sigma_h = float(np.sum((piA - piB) * LPh)); sigma_v = float(np.sum((piB - piA) * LPv))
    # the linearized parts: replace ln P(s | a) by (s / 2) L1 a (plus the s-independent part, which cancels in a difference of two averages over
    # distributions with the same marginals): sum_j (s_j / 2) L1 a_j over the layer, as a (nv, nh) array
    L1 = chain.L1
    lin_h = (0.5 * L1 * (ah @ Sh.T)).numpy()                          # (nv, nh): sum_j h_j L1 a_j(v) / 2
    lin_v = (0.5 * L1 * (av @ Sv.T)).numpy().T                        # (nv, nh)
    sigma_lin = float(np.sum((piA - piB) * lin_h)) + float(np.sum((piB - piA) * lin_v))
    out = dict(n_v=chain.n_v, n_h=chain.n_h, pi_v=pi_v, pi_h=pi_h, tv_AB=tv, H_A=H_A, H_B=H_B, kl_AB=kl_AB, kl_BA=kl_BA, sigma_jeffreys=kl_AB + kl_BA,
               sigma_h=sigma_h, sigma_v=sigma_v, sigma=sigma_h + sigma_v, sigma_lin=sigma_lin, sigma_nl=sigma_h + sigma_v - sigma_lin,
               n_spins=chain.n_v + chain.n_h)
    out["sigma_per_spin"] = out["sigma"] / out["n_spins"]
    # the heat: <Delta E_h> over the hidden half step from pi_B
    E = (-(Sv @ chain.W) @ Sh.T - (Sv @ (chain.a + chain.field_v))[:, None] - (Sh @ (chain.b + chain.field_h))[None, :]).numpy()   # (nv, nh)
    out["dE_h"] = float(np.sum(piA * E) - np.sum(piB * E))        # <E>_A - <E>_B = <E(v, h')> - <E(v, h)> over the hidden step
    # the layer fluctuations (the marginals) along the top singular directions, for the FDR check
    out["Sv"], out["Sh"] = Sv, Sh
    if currents:
        out.update(current_h=half_step_current(piB, Ph, pi_v, axis=1), current_v=half_step_current(piA.T, Pv, pi_h, axis=1))
        out["current"] = out["current_h"] + out["current_v"]
    if fit:
        for name, pi in (("B", piB), ("A", piA)):
            f = boltzmann_fit(pi, Sv, Sh)
            H_pi = H_B if name == "B" else H_A
            out[f"fit_{name}"] = dict(kl=f["kl"], kl_entropy_form=f["H_fit"] - H_pi, H_fit=f["H_fit"], kl_over_H=f["kl"] / H_pi if H_pi > 0 else float("nan"),
                                      moment_residual=f["moment_residual"], W_fit_scale=f["W_scale"], iters=f["iters"])
    return out


def boltzmann_fit(pi: np.ndarray, Sv: Tensor, Sh: Tensor, iters: int = 400) -> Dict[str, float]:
    """Maximum-likelihood fit of p(v, h) = exp(v W h + a v + b h) / Z to a joint pi over (2^N_v, 2^N_h) by L-BFGS on the convex negative
    log-likelihood (the moments <v h^T>, <v>, <h> of pi are matched at the optimum); log Z by enumeration of the visible states with the hidden
    layer summed in closed form. Returns KL(pi || p*), the fitted model's entropy and the moment residual."""
    P = torch.tensor(pi, dtype=torch.float64)
    pv = P.sum(1); ph = P.sum(0)
    m_v = pv @ Sv; m_h = ph @ Sh; m_vh = Sv.T @ P @ Sh
    nv_, nh_ = Sv.shape[1], Sh.shape[1]
    W = torch.zeros(nv_, nh_, dtype=torch.float64, requires_grad=True)
    a = torch.zeros(nv_, dtype=torch.float64, requires_grad=True); b = torch.zeros(nh_, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, a, b], lr=1.0, max_iter=iters, tolerance_grad=1e-12, tolerance_change=1e-15, history_size=50, line_search_fn="strong_wolfe")

    def logZ():
        hid = Sv @ W + b[None]                                        # (nv, N_h)
        F = Sv @ a + torch.logaddexp(hid, -hid).sum(1)
        return torch.logsumexp(F, 0)

    def closure():
        opt.zero_grad()
        nll = logZ() - (m_vh * W).sum() - m_v @ a - m_h @ b          # - <ln p>_pi up to the entropy of pi
        nll.backward(); return nll
    opt.step(closure)
    with torch.no_grad():
        lz = logZ()
        logp = (Sv @ W) @ Sh.T + (Sv @ a)[:, None] + (Sh @ b)[None, :] - lz     # (nv, nh)
        p = logp.exp()
        kl = float((P * (torch.log(torch.where(P > 0, P, torch.ones_like(P))) - logp)).sum())
        H_fit = float(-(p * logp).sum())
        resid = float(max((Sv.T @ p @ Sh - m_vh).abs().max(), (p.sum(1) @ Sv - m_v).abs().max(), (p.sum(0) @ Sh - m_h).abs().max()))
    return dict(kl=kl, H_fit=H_fit, moment_residual=resid, W_scale=float(W.detach().abs().mean()), iters=opt.state[opt._params[0]].get("n_iter", -1))


def exact_layer_response(chain: Chain, layer: str, d: Tensor, eps: float) -> Dict[str, float]:
    """The exact FDR of one layer on a small chain: var(d . s) under the stationary marginal and d<d . s>/d eps by the central difference of the
    exact stationary marginals at +-eps (and the linearity check at 2 eps)."""
    save = (chain.field_v.clone(), chain.field_h.clone())
    dd = d.double()

    def mean_proj(field_value):
        if layer == "v":
            chain.field_v = save[0] + field_value * dd
        else:
            chain.field_h = save[1] + field_value * dd
        ex = exact_stationary(chain, currents=False, fit=False)
        chain.field_v, chain.field_h = save[0].clone(), save[1].clone()
        S = ex["Sv"] if layer == "v" else ex["Sh"]; pi = ex["pi_v"] if layer == "v" else ex["pi_h"]
        proj = (S @ dd).numpy()
        return float(pi @ proj), float(pi @ proj ** 2 - (pi @ proj) ** 2)
    m0, chi = mean_proj(0.0)
    out = dict(layer=layer, eps=eps, chi=chi, mean=m0)
    for m in (1.0, 2.0):
        mp, _ = mean_proj(m * eps); mm, _ = mean_proj(-m * eps)
        out[f"R{'' if m == 1.0 else '_x2'}"] = (mp - mm) / (2 * m * eps)
    out["T_eff"] = chi / out["R"] if out["R"] != 0 else float("nan"); out["linearity"] = out["R_x2"] / out["R"] if out["R"] != 0 else float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the planted small instances and the machine family on one coupling matrix
# ---------------------------------------------------------------------------------------------------------------------
def effective_coupling_circuit(chain: CircuitChain, u: np.ndarray) -> float:
    """The collapse scout's w_eff along u for the circuit: sqrt(u^T J' J^T u), J = sqrt(2 beta N_v / pi) W / M_h, J' = sqrt(2 beta N_h / pi) W / M_v."""
    W = chain.W.numpy(); Mh = chain.M_h().numpy(); Mv = chain.M_v().numpy()
    J = math.sqrt(2 * chain.beta * chain.n_v / math.pi) * W / Mh[None, :]
    Jp = math.sqrt(2 * chain.beta * chain.n_h / math.pi) * W / Mv[:, None]
    return math.sqrt(max(float(u @ (Jp @ J.T) @ u), 0.0))


def effective_coupling_rbm(W: np.ndarray, u: np.ndarray, beta_h: float = 1.0, beta_v: float = 1.0) -> float:
    """w_eff along u for a logistic chain at (beta_h, beta_v): the linearized two-sweep gain sqrt(u^T (beta_v W)(beta_h W)^T u) = sqrt(beta_h beta_v) |W^T u|."""
    return math.sqrt(beta_h * beta_v) * float(np.linalg.norm(W.T @ u))


def effective_coupling_probit(chain: ProbitChain, u: np.ndarray) -> float:
    W = chain.W.numpy()
    J = math.sqrt(2 / math.pi) * chain.g_h * W; Jp = math.sqrt(2 / math.pi) * chain.g_v * W
    return math.sqrt(max(float(u @ (Jp @ J.T) @ u), 0.0))


def rbm_scale(n_v: int, n_h: int, sigma0: float, beta: float) -> float:
    """W_rbm = scale x W_circuit: the scale under which the logistic RBM's linearized two-sweep gain equals the circuit's at its init normalization
    (M frozen at c): sqrt(beta) / (sigma0 (N_v N_h)^(1/4)). At N_h = N_v it is the Bachtis init rule sigma0_rbm = 0.632 / (2 sqrt N)."""
    return math.sqrt(beta) / (sigma0 * (n_v * n_h) ** 0.25)


def machine_family(W: Tensor, n_v: int, n_h: int, sigma0: float = 1e-3, beta: float = 0.1, g_leak: float = 1e-4, a=None, b=None) -> Dict[str, Chain]:
    """The four machines on one coupling matrix W in the circuit's units (siemens): the circuit; the matched probit RBM (the disorder scout's
    rkm.ProbitRBM: g_h = sqrt(beta N_v) / c_h, c_h = N_v sigma0 sqrt(2/pi), g_v likewise); the two-temperature LOGISTIC RBM on W_rbm = rbm_scale x W
    at (beta_h, beta_v) = ((N_h/N_v)^(1/4), (N_v/N_h)^(1/4)), whose conditionals equal the matched RBM's to first order in the field (2 beta_h W_rbm
    = L1 g_h W); and the ordinary RBM on W_rbm at (1, 1): the same round-trip gain at equal temperatures. Biases are mapped with W."""
    s = rbm_scale(n_v, n_h, sigma0, beta)
    c_h = n_v * sigma0 * math.sqrt(2 / math.pi); c_v = n_h * sigma0 * math.sqrt(2 / math.pi)
    a_ = a if a is not None else torch.zeros(n_v, dtype=torch.float64); b_ = b if b is not None else torch.zeros(n_h, dtype=torch.float64)
    q = (n_h / n_v) ** 0.25
    return {"circuit": CircuitChain(W, a_, b_, beta=beta, g_leak=g_leak),
            "rbm_t": ProbitChain(W, a_, b_, g_h=math.sqrt(beta * n_v) / c_h, g_v=math.sqrt(beta * n_h) / c_v),
            "rbm_2t": LogisticChain(W * s, a_ * s, b_ * s, beta_h=q, beta_v=1.0 / q),
            "rbm": LogisticChain(W * s, a_ * s, b_ * s, 1.0, 1.0)}


def planted_W(n_v: int, n_h: int, c: float, seed: int, sigma0: float = 1e-3) -> Tuple[Tensor, np.ndarray, np.ndarray]:
    """W = sigma0 (Z + c u0 v0^T) with Z ~ N(0, 1) i.i.d., u0 and v0 unit vectors with +-1/sqrt(N) entries (a planted single mode); c = 0 is the random init."""
    g = torch.Generator().manual_seed(seed)
    Z = torch.randn(n_v, n_h, generator=g, dtype=torch.float64)
    u0 = torch.where(torch.rand(n_v, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(n_v)
    v0 = torch.where(torch.rand(n_h, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(n_h)
    W = sigma0 * (Z + c * u0[:, None] * v0[None, :])
    return W, u0.numpy(), v0.numpy()


def top_direction(W: Tensor) -> Tuple[np.ndarray, np.ndarray]:
    U, S, Vt = np.linalg.svd(W.numpy(), full_matrices=False)
    return U[:, 0], Vt[0]


def planted_instance(n_v: int, n_h: int, w_target: Optional[float], seed: int, sigma0: float = 1e-3, beta: float = 0.1, g_leak: float = 1e-4, c_max: float = 400.0):
    """The planted coupling matrix whose CIRCUIT w_eff along its own top left singular vector equals w_target (bisection on c; None = the random init,
    c = 0), with the top directions and every machine's own w_eff along u1."""
    def weff_of(c):
        W, _, _ = planted_W(n_v, n_h, c, seed, sigma0)
        u1, _ = top_direction(W)
        return effective_coupling_circuit(CircuitChain(W, beta=beta, g_leak=g_leak), u1), W
    if w_target is None:
        c = 0.0; w, W = weff_of(0.0)
    else:
        lo, hi = 0.0, c_max
        w_lo, _ = weff_of(lo); w_hi, _ = weff_of(hi)
        if not (w_target > w_lo):
            raise ValueError(f"planted_instance: the target circuit w_eff {w_target:.4f} is at or below the bulk edge {w_lo:.4f} of the realization (N_v {n_v}, N_h {n_h}, seed {seed}): "
                             f"a target there is a bulk direction, not a planted mode (w_target None is the random init)")
        if not (w_target < w_hi):
            raise ValueError(f"planted_instance: the target w_eff {w_target:.4f} is above the reach {w_hi:.4f} of c_max {c_max}")
        for _ in range(60):
            c = 0.5 * (lo + hi); w, W = weff_of(c)
            if w < w_target:
                lo = c
            else:
                hi = c
        c = 0.5 * (lo + hi); w, W = weff_of(c)
    u1, v1 = top_direction(W)
    fam = machine_family(W, n_v, n_h, sigma0, beta, g_leak)
    weff = dict(circuit=effective_coupling_circuit(fam["circuit"], u1), rbm_t=effective_coupling_probit(fam["rbm_t"], u1),
                rbm_2t=effective_coupling_rbm(fam["rbm_2t"].W.numpy(), u1, fam["rbm_2t"].beta_h, fam["rbm_2t"].beta_v),
                rbm=effective_coupling_rbm(fam["rbm"].W.numpy(), u1))
    return dict(W=W, c=c, u1=u1, v1=v1, weff=weff, family=fam, sv=np.linalg.svd(W.numpy(), compute_uv=False)[:3].tolist())
