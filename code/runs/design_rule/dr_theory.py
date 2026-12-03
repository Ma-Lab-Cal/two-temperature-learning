"""Task e4-design-rule: the design rule and its predictions from the untrained couplings, the noise levels and the data alone (no training row).

Gain rule (A1).  Circuit gains: J = sqrt(2 beta_h N_v / pi) W / M_h, J' = sqrt(2 beta_v N_h / pi) W / M_v (e4_rkm_collapse.effective_coupling), so for the same
couplings the loop gain w_eff^2 = K_h K_v of every direction scales with sqrt(beta_h beta_v) = c beta (beta = 0.1; c = comparator-gain scale, y the split
beta_h = c beta y, beta_v = c beta / y).  The random couplings alone put the leading loop amplitude at w_edge(c) = sqrt(c) w_edge1 (random-matrix edge,
w_edge1 = sqrt(beta)(1 + sqrt r) / r^(1/4) up to finite-size terms, read from the machine's own W0).  The loop gain of a random mode reaches one (Eq. onset)
at c_crit = 1 / w_edge1^2.  RULE: c* = (w_t / w_edge1)^2 with w_t = 0.95: the largest comparator gain at which the untrained machine is still
disordered, with a 5 percent margin in amplitude.
Onset time (clock).  A learned rank-one mode grows as dW/dt ~ (data term) ~ sqrt(c) in the units in which K_h K_v = c s^2 (s: mode strength at c = 1), and orders when
c s^2 = w_c^2, i.e. s* = w_c / sqrt(c).  Starting from the machine's own initial strength s0 along the data's mean direction (u = <x>/|<x>| through the same J, J'),
    t1(c) / t1(1) = [ (w_c / sqrt(c) - s0) / c^gamma ] / (w_c - s0),    w_c = 1.0 (Eq. onset), gamma = 0.30 (fitted on development rows dev1, m = 1, c = 0.5 to 2.5).
Conduction law (A2, A3).  e4ts_flow2.heat at W0 with the layer gains of (beta_h, beta_v): the linearized entropy production sigma_lin(0) (the heat
Q ~ (beta_v^eff - beta_h^eff) n_v n_h sum_k lambda_k^2 / (1 + g_k) of main.tex Eq. conduction); it vanishes at equal effective temperatures (y = r^-1/2).
"""
import math, sys
import numpy as np
import torch

BETA = 0.1
WT = 0.95; WC = 1.0; GAMMA = 0.30


def w0_quantities(W0, X, beta=BETA, leak=1e-4):
    """w_edge1 (leading loop amplitude of W0 at beta both layers) and s0 (loop amplitude along the data's mean direction)."""
    W = torch.as_tensor(W0, dtype=torch.float64); n_v, n_h = W.shape
    Mh = W.abs().sum(0) + leak; Mv = W.abs().sum(1) + leak
    J = math.sqrt(2 * beta * n_v / math.pi) * W / Mh[None, :]; Jp = math.sqrt(2 * beta * n_h / math.pi) * W / Mv[:, None]
    G = (Jp @ J.T).numpy()
    U = np.linalg.svd(W.numpy(), full_matrices=False)[0][:, 0]
    w_edge1 = math.sqrt(max(float(U @ G @ U), 0.0))
    mu = X.mean(0); u = mu / np.linalg.norm(mu)
    s0 = math.sqrt(max(float(u @ G @ u), 0.0))
    return w_edge1, s0


def rule_c(w_edge1, wt=WT):
    return (wt / w_edge1) ** 2


def onset_ratio(c, s0, wc=WC, gamma=GAMMA):
    return ((wc / math.sqrt(c) - s0) / c ** gamma) / (wc - s0)
