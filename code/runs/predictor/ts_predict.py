"""Task e4-th-slope: the revised predictor of the heat-law coefficient k_e, for the test set held-out task.

Inputs (nothing from the machine's training):
  law      'probit' or 'logistic' (the unit-slope response f = erf(sqrt(pi) x / 2) or tanh)
  W0       the initial couplings (N_v, N_h), in the units the link gains multiply (spin units)
  k_h, k_v the link gains: the hidden unit j draws +1 with probability Phi(k_h,j F_j) (probit) or sigmoid(2 k_h,j F_j) (logistic), F_j = (v W + b)_j;
           arrays (per unit) or scalars; for the circuit (rkm.TwinRKM) pass circuit=(beta, g_leak) and the gains are recomputed from the
           conductance sums of the current couplings at every step, k_h,j = sqrt(beta N_v) / (sum_i |w_ij| + |b_j| + g_leak)
  X        the training data (P, N_v) in +-1 spins
  rate     the learning rate of the product rule dW = (rate/2) (<x y^T>_data - <v' h^T>_PCD) (the landed trainers: 1.275e-6 on the dense protocol)
Protocol assumptions (those of every landed general-2t / held-out row): PCD-1 with stationary persistent chains, biases learned by the same rule
from zero, the reading at the first chi checkpoint with e_tot >= e_read (default 0.2) by the chi protocol (chains from data rows, 300 sweeps,
75 discarded), k_e = (1 - slin / slin_0) / e on the linearized entropy production.
Output: dict with k_e (the prediction), the predicted update of the reading, w_eff and slaving ratio there, the variants without the slow-mode
variance and on the heat Q instead of slin, the circuit's gain drift.

Method (report section 3): the mean-field learning flow (ts_flow3.flow, K slow modes) carries W, a, b from W0 to the update where the reduced chain's
time-mean ordered energy reaches e_read; the heat there is the per-unit linear-Gaussian closure on the predicted couplings (ts_flow3.heat_adiabatic)
with each unit's noise and slope averaged over the slow-mode chain's samples at its bulk field variance."""
from __future__ import annotations
import time
import numpy as np
import ts_flow2 as F2
import ts_flow3 as F


def visible_pattern(X):
    """the top eigenvector of <x x^T> with the sign of the data mean, mean square 1 (pred_data.visible_pattern)."""
    C = X.T @ X / X.shape[0]; w, V = np.linalg.eigh(C); u = V[:, -1]
    if u @ X.mean(0) < 0:
        u = -u
    return u * np.sqrt(len(u))


def predict_k_e(law, W0, k_h, k_v, X, rate=1.2750000000000002e-06, circuit=None, e_read=0.2, seed=0, n_chains=2048, log=None):
    """version 3 (the declared candidate for test set): the K-mode learning flow to the reading, then the adiabatic per-unit heat.
    k_e = (1 - slin / slin_0) / e with e the chain's time-mean ordered energy over the slow pairs at the predicted parameters (about e_read)."""
    W0 = np.asarray(W0, float); X = np.asarray(X, float); nv, nh = W0.shape
    k_h = np.broadcast_to(np.asarray(k_h, float), (nh,)).copy(); k_v = np.broadcast_to(np.asarray(k_v, float), (nv,)).copy()
    mach = F.Machine(law, k_h, k_v, circuit)
    xi = visible_pattern(X); t0 = time.time()
    res = F.flow(mach, X, xi, W0, rate, e_stop=e_read, seed=seed, log=log)
    W, a, b, info = res["W"], res["a"], res["b"], res["info"]
    H = F.heat_adiabatic(mach, X, xi, W, a, b, seed=seed, n_chains=n_chains); P0 = F.heat0(mach, W0)
    kh1, kv1 = mach.gains(W, a, b); kh0, kv0 = mach.gains(W0, np.zeros(nv), np.zeros(nh))
    ub = lambda k: F.unit_beta(law, k).mean()
    return dict(k_e=(1 - H["slin"] / P0["slin"]) / H["e"], k_e_at_e_read=(1 - H["slin"] / P0["slin"]) / e_read, k_e_Q=(1 - H["Q"] / P0["Q"]) / H["e"],
                update=float(res["step"]), w_eff=info["w"], w_slow_modes=info.get("w_k"), n_slow_modes=info.get("K"), s=H["s"], e_chain=H["e"], e_per_pair=H["e_k"],
                gain_product_ratio=float(ub(kh1) * ub(kv1) / (ub(kh0) * ub(kv0))), timeout=bool(res.get("timeout", False)),
                W=W, a=a, b=b, seconds=time.time() - t0)


def predict_k_e_v2(law, W0, k_h, k_v, X, rate=1.2750000000000002e-06, circuit=None, e_read=0.2, seed=0, log=None):
    """version 2 (one slow mode, Gaussian slow-mode variance): kept as the cross-check; fails where a second data direction nears its
    transition before the reading (H09)."""
    W0 = np.asarray(W0, float); X = np.asarray(X, float); nv, nh = W0.shape
    k_h = np.broadcast_to(np.asarray(k_h, float), (nh,)).copy(); k_v = np.broadcast_to(np.asarray(k_v, float), (nv,)).copy()
    mach = F2.Machine(law, k_h, k_v, circuit); xi = visible_pattern(X)
    res = F2.flow(mach, X, xi, W0, rate, e_stop=e_read, seed=seed, log=log)
    W, a, b, info = res["W"], res["a"], res["b"], res["info"]; zv, zh = np.zeros(nv), np.zeros(nh)
    betas = lambda Wx, ax, bx: tuple(F2.unit_beta(law, k) for k in mach.gains(Wx, ax, bx))
    bh0, bv0 = betas(W0, zv, zh); bh, bv = betas(W, a, b)
    P0 = F2.heat(law, W0, zv, zh, bh0, bv0, 0.0, 1.0, 0.0, 0.0)
    P = F2.heat(law, W, a, b, bh, bv, e_read, info["s"], info["Kv"] ** 2 * info["var_h"], info["Kh"] ** 2 * info["var_v"])
    return dict(k_e=(1 - P["slin"] / P0["slin"]) / e_read, update=float(res["step"]), s=info["s"])


if __name__ == "__main__":
    # example: a held-out-task machine built exactly as its training row (needs the work tree of ts_mach.py)
    import sys, json
    import ts_mach as M
    name, seed = sys.argv[1], int(sys.argv[2])
    d = M.machine(name, seed)
    r = predict_k_e(d["law"], d["W"], d["k_h"], d["k_v"], d["spins"], circuit=(d["beta"], d["g_leak"]) if d["spec"]["circuit"] else None, seed=seed)
    print(json.dumps({k: v for k, v in r.items() if not isinstance(v, np.ndarray)}, indent=1))
