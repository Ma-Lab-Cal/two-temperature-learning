"""Task e4-th-peak: the revised first-transition predictor (peak position, peak heights) and the finite-size expectation of the declared
heat-flow kink estimator, from a machine's initial couplings, noise levels, training rate and data only.

    predict(law, n_v, n_h, tau, V_h, V_v, W0, g_h, g_v, rate, spins, eta=None, circuit=None, seed=0) -> dict

Pipeline (each step a theory statement of report.md):
  1. reduced learning dynamics (th_learn.Learner): the trajectory w(t), H_v(t), H_h(t) of the coupling along the first feature and of the
     learned biases as fields along it;
  2. the field chain (th_chain.FieldChain, the declared reduced chain plus the bias fields) on a dense w grid with H_v(w), H_h(w) from (1):
     the training rows' reading reproduced (128 data-started chains, 300 sweeps, 75 discarded, connected chi, the dense reader: each layer's
     raw maximum over the grid, per repetition; w at the visible maximum), 16 repetitions;
  3. the kink: the rows' checkpoint schedule (every 10 updates until w >= 0.90, then every update) mapped to w by (1), the heat
     1 - c_v q_v - c_h q_h with q_l = <m_l^2> from (2) and c_l the closed linear-Gaussian theory's first-order coefficients at W0
     (theory_lg.coefficients, Gaussian modes), and the declared continuous two-segment fit on the checkpoints up to 1.5 x the predicted peak
     update (its breakpoint is invariant under y -> A + B y, so only the shape of q(w) and the sampling enter).
circuit: None, or dict(beta=0.1, g_leak=1e-4) for rkm.TwinRKM; then g_h, g_v are the mean initial gains and the gains drift with the
conductance sums (Learner.circuit).
"""
from __future__ import annotations
import math
import numpy as np
import pred_theory as T
from experiments import pred_data as BD
import theory_lg as LG
from pred_kappa import eta_kappa
from pred_measure import two_segment_fit
from th_learn import Learner

W_ON = 0.90


def checkpoints(tr, t_max):
    """the rows' chi checkpoint schedule on the predicted trajectory: every 10 updates until w >= W_ON, then every update."""
    t = np.arange(0, int(t_max) + 1); w = np.interp(t, tr["t"], tr["w"])
    dense = np.cumsum(w >= W_ON) > 0
    sel = dense | (t % 10 == 0)
    return t[sel], w[sel]


def predict(law, n_v, n_h, tau, V_h, V_v, W0, g_h, g_v, rate, spins, eta=None, circuit=None, seed=0, reps=16, w_step=0.001, w_hi=1.45,
            var="marg", kappa_h=2.393):
    xi, _ = BD.visible_pattern(spins); m0 = spins @ xi / n_v
    eta = eta_kappa(n_h, kappa_h) if eta is None else eta
    L = Learner(law, n_v, n_h, tau, V_h, V_v, g_h, g_v, W0, rate, spins, xi, eta, var=var, circuit=circuit)
    tr = L.run(40000, dt=10, reps=2, seed=seed, w_stop=w_hi + 0.01)
    # dense chain curve along the predicted trajectory (w is increasing along it; H as functions of w)
    order = np.argsort(tr["w"]); wt = tr["w"][order]
    w_hi = min(w_hi, float(tr["w"].max()))
    W = np.round(np.concatenate([np.arange(0.60, 0.9499, 0.01), np.arange(0.95, w_hi + 1e-9, w_step)]), 4)
    Hv = np.interp(W, wt, tr["Hv"][order]); Hh = np.interp(W, wt, tr["Hh"][order])
    rng = np.random.default_rng(1000 + seed)
    cv, ch, m2v, m2h = [], [], [], []
    for w, hv, hh in zip(W, Hv, Hh):
        r_ = reps if w >= 0.95 else 2
        x0 = rng.choice(m0, 128 * r_, replace=True)
        o = L.pc.measure_f(w, hv, hh, x0, reps=r_, rng=rng)
        cv.append(np.resize(o["chi_v"], reps)); ch.append(np.resize(o["chi_h"], reps)); m2v.append(o["m2_v"].mean()); m2h.append(o["m2_h"].mean())
    cv, ch, m2v, m2h = np.array(cv), np.array(ch), np.array(m2v), np.array(m2h)
    win = W >= 0.95
    iv = [int(np.argmax(np.where(win, cv[:, j], -1))) for j in range(reps)]; ih = [int(np.argmax(np.where(win, ch[:, j], -1))) for j in range(reps)]
    w_peak = float(np.mean(W[iv])); chi_v = float(np.mean([cv[i, j] for j, i in enumerate(iv)])); chi_h = float(np.mean([ch[i, j] for j, i in enumerate(ih)]))
    t_peak = float(np.interp(w_peak, wt, tr["t"][order]))
    # the kink estimator
    lam2 = np.linalg.svd(W0, compute_uv=False) ** 2
    bh, bv = math.sqrt(2 / math.pi) * g_h, math.sqrt(2 / math.pi) * g_v
    c_v, c_h, Q0 = LG.coefficients(law, bh, bv, lam2, n_v, n_h, kind="gauss")
    tc, wc_ = checkpoints(tr, 1.5 * t_peak)
    q = c_v * np.interp(wc_, W, m2v) + c_h * np.interp(wc_, W, m2h)
    fit = two_segment_fit(wc_, 1.0 - q)
    # the same estimator on the field-free chain and at the asymptotic w_c
    return dict(w_peak=w_peak, w_peak_sd=float(np.std(W[iv], ddof=1)), chi_v=chi_v, chi_h=chi_h, ratio=chi_h / chi_v, t_peak=t_peak,
                w_kink=fit["breakpoint"] if fit else None, c_v=float(c_v), c_h=float(c_h),
                w_c_nominal=T.w_c(law, V_h, V_v), w_c_sc=T.w_c(law, Q0["V_h"], Q0["V_v"]),
                Hv_peak=float(np.interp(w_peak, W, Hv)), Hh_peak=float(np.interp(w_peak, W, Hh)), r0=L.r0, w0=float(tr["w"][0]),
                traj={k: v.tolist() for k, v in tr.items()}, curve=dict(w=W.tolist(), chi_v=cv.mean(1).tolist(), chi_h=ch.mean(1).tolist(),
                                                                        m2_v=m2v.tolist(), m2_h=m2h.tolist(), Hv=Hv.tolist(), Hh=Hh.tolist()))


# ---------------------------------------------------------------------------------------------------------------------------------------
# version 2: the learned hidden profile and per-bin hidden bias (th_learn2); this is the predictor delivered for test set
# ---------------------------------------------------------------------------------------------------------------------------------------
def _interp_rec(tr, w):
    """the trajectory record (hidden pattern, per-bin hidden field, visible field) at coupling w, linear between the bracketing ODE steps
    (on the rising part of the trajectory)."""
    W = tr["w"]; top = int(np.argmax(W)); W = W[:top + 1]
    i = int(np.clip(np.searchsorted(W, w), 1, W.size - 1)); a = float(np.clip((w - W[i - 1]) / max(W[i] - W[i - 1], 1e-12), 0, 1))
    mix = lambda k: (1 - a) * tr[k][i - 1] + a * tr[k][i]
    return mix("ph"), mix("Hk"), float(mix("Hv")), float((1 - a) * tr["t"][i - 1] + a * tr["t"][i])


def predict2(law, n_v, n_h, tau, V_h, V_v, W0, g_h, g_v, rate, spins, circuit=None, seed=0, reps=16, w_step=0.001, w_hi=1.45, var="marg",
             ablation=True, V_chain=None, freeze_bias=False):
    """the revised first-transition and kink predictions (version 2). Returns w_peak (onset coupling), chi_v, chi_h (connected peaks, dense
    reader), the predicted hidden pattern's fourth moment at the peak, t_peak (updates), the kink estimator's expectation w_kink, and the
    references w_c (nominal and self-consistent field variances); with ablation, the same chain without the bias fields (w_peak_nobias,
    w_kink_nobias)."""
    from th_learn2 import Learner2
    xi, _ = BD.visible_pattern(spins); m0 = spins @ xi / n_v
    L = Learner2(law, n_v, n_h, tau, V_h, V_v, g_h, g_v, W0, rate, spins, xi, var=var, circuit=circuit, V_chain=V_chain)
    tr = L.run(seed=seed, w_stop=w_hi + 0.01, freeze_bias=freeze_bias)
    w_top = float(tr["w"].max()); w_hi = min(w_hi, w_top)
    W = np.round(np.concatenate([np.arange(0.60, 0.9499, 0.01), np.arange(0.95, w_hi + 1e-9, w_step)]), 4)
    W = W[W >= tr["w"][0]]
    rng = np.random.default_rng(1000 + seed)
    variants = ("bias", "nobias") if ablation else ("bias",)
    C = {v: dict(cv=[], ch=[], m2v=[], m2h=[]) for v in variants}; T_of_w, kurt = [], []
    for w in W:
        ph, Hk, Hv, tt = _interp_rec(tr, w); T_of_w.append(tt); kurt.append(float(L.wk @ ph ** 4))
        r_ = reps if w >= 0.95 else 2
        for v in variants:
            x0 = rng.choice(m0, 128 * r_, replace=True)
            o = L.pc.measure(w, ph, L.wk, Hk if v == "bias" else 0 * Hk, Hv if v == "bias" else 0.0, x0, reps=r_, rng=rng)
            C[v]["cv"].append(np.resize(o["chi_v"], reps)); C[v]["ch"].append(np.resize(o["chi_h"], reps))
            C[v]["m2v"].append(o["m2_v"].mean()); C[v]["m2h"].append(o["m2_h"].mean())
    T_of_w = np.array(T_of_w); kurt = np.array(kurt)
    lam2 = np.linalg.svd(W0, compute_uv=False) ** 2
    bh, bv = math.sqrt(2 / math.pi) * g_h, math.sqrt(2 / math.pi) * g_v
    c_v, c_h, Q0 = LG.coefficients(law, bh, bv, lam2, n_v, n_h, kind="gauss")
    out = dict(V_chain=list(L.V_chain), c_v=float(c_v), c_h=float(c_h), w_c_nominal=T.w_c(law, V_h, V_v), w_c_sc=T.w_c(law, Q0["V_h"], Q0["V_v"]), w0=float(tr["w"][0]), r0=L.r0,
               traj={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tr.items() if k in ("t", "w", "Hv", "e", "mv", "mh", "chi_v", "chi_h", "kurt_h", "Hh_proj")},
               curve=dict(w=W.tolist(), t=T_of_w.tolist(), kurt_h=kurt.tolist()))
    win = W >= 0.95
    for v in variants:
        cv = np.array(C[v]["cv"]); ch = np.array(C[v]["ch"]); m2v = np.array(C[v]["m2v"]); m2h = np.array(C[v]["m2h"])
        iv = [int(np.argmax(np.where(win, cv[:, j], -1))) for j in range(reps)]; ih = [int(np.argmax(np.where(win, ch[:, j], -1))) for j in range(reps)]
        w_peak = float(np.mean(W[iv])); t_peak = float(np.interp(w_peak, W, T_of_w))
        # the rows' checkpoints (every 10 updates until w >= 0.90, then every update) up to 1.5 x the peak update, mapped to w
        tt = np.arange(0, int(1.5 * t_peak) + 1); ww = np.interp(tt, T_of_w, W, left=W[0])
        dense = np.cumsum(ww >= W_ON) > 0; sel = dense | (tt % 10 == 0); wc_ = ww[sel]
        q = c_v * np.interp(wc_, W, m2v) + c_h * np.interp(wc_, W, m2h)
        fit = two_segment_fit(wc_, 1.0 - q)
        sfx = "" if v == "bias" else "_nobias"
        out.update({f"w_peak{sfx}": w_peak, f"w_peak_sd{sfx}": float(np.std(W[iv], ddof=1)), f"chi_v{sfx}": float(np.mean([cv[i, j] for j, i in enumerate(iv)])),
                    f"chi_h{sfx}": float(np.mean([ch[i, j] for j, i in enumerate(ih)])), f"t_peak{sfx}": t_peak, f"w_kink{sfx}": fit["breakpoint"] if fit else None,
                    f"kurt_h_peak{sfx}": float(np.interp(w_peak, W, kurt))})
        out["curve"][f"chi_v{sfx}"] = cv.mean(1).tolist(); out["curve"][f"chi_h{sfx}"] = ch.mean(1).tolist(); out["curve"][f"m2_v{sfx}"] = m2v.tolist(); out["curve"][f"m2_h{sfx}"] = m2h.tolist()
    out["ratio"] = out["chi_h"] / out["chi_v"]
    out["Hv_peak"], out["Hh_peak"] = float(np.interp(out["w_peak"], tr["w"][:int(np.argmax(tr["w"])) + 1], tr["Hv"][:int(np.argmax(tr["w"])) + 1])), \
        float(np.interp(out["w_peak"], tr["w"][:int(np.argmax(tr["w"])) + 1], tr["Hh_proj"][:int(np.argmax(tr["w"])) + 1]))
    return out


# ---------------------------------------------------------------------------------------------------------------------------------------
# step 4 (optional, numerical, a priori): the planted-machine calibration of the large-hidden-layer check (report section 3.4, SI P.4)
# ---------------------------------------------------------------------------------------------------------------------------------------
def planted_offset(law, n_v, n_h, tau, y, W0, g_h, g_v, spins, V_chain, seed=0, half_width=0.035, step=0.005, reps=6, sampler=None):
    """the exact sampler against the nominal-variance chain on the planted machine W0 + theta xi_hat eta0^T (no biases, the machine's own W0
    and data, nothing from training): returns delta = w_peak(sampler) - w_peak(chain) of the connected visible chi, to be added to the
    predicted peak and kink. sampler: a callable(W) -> model with sample_h, sample_v, field_h, field_v, n_v, n_h (default: the probit or
    logistic two-temperature RBM of the general grid at set_betas(0.1 y, 0.1 / y)); circuits need their own sampler."""
    import torch
    from th_fullsim import full_measure
    from th_learn2 import ProfileChain
    K = math.sqrt(2 / math.pi)
    xi, _ = BD.visible_pattern(spins); xh = xi / math.sqrt(n_v); y0 = W0.T @ xh; eta0 = y0 / np.linalg.norm(y0)
    if sampler is None:
        from clln_edges import rkm
        model = rkm.ProbitRBM(n_v, n_h, 1e-3, seed, 0.1); model.set_betas(0.1 * y, 0.1 / y)
    else:
        model = sampler
    X = torch.tensor(spins, dtype=torch.float32); gen = torch.Generator().manual_seed(17 + seed); rng = np.random.default_rng(23 + seed)

    circ = hasattr(model, "gain_h") and callable(getattr(model, "gain_h"))

    def wof(W, s1):
        """the coupling as the rows report it: frozen probit gains, or the circuit's current mean conductance-normalized gains"""
        if not circ:
            return K * math.sqrt(g_h * g_v) * s1
        gh_ = math.sqrt(model.beta * n_v) / (np.abs(W).sum(0) + model.g_leak).mean(); gv_ = math.sqrt(model.beta * n_h) / (np.abs(W).sum(1) + model.g_leak).mean()
        return K * math.sqrt(gh_ * gv_) * s1

    def machine(wt):
        lo, hi = 0.0, 1.0
        for _ in range(50):
            th = 0.5 * (lo + hi); Wt = W0 + th * np.outer(xh, eta0); s1 = np.linalg.norm(Wt, 2)
            lo, hi = (th, hi) if wof(Wt, s1) < wt else (lo, th)
        W = W0 + th * np.outer(xh, eta0); U, s, Vt = np.linalg.svd(W, full_matrices=False); u1, v1 = U[:, 0], Vt[0]; sg = np.sign(u1 @ xi)
        return W, u1 * sg, v1 * sg, wof(W, s[0])

    def chain_chi(wt):
        W, u1, v1, w = machine(wt); pvh, wvh = T.group(v1 * math.sqrt(n_h))
        pc = ProfileChain(law, n_v, n_h, tau, V_chain[0], V_chain[1], u1 * math.sqrt(n_v), var="marg")
        return w, float(pc.measure(w, pvh, wvh, None, 0.0, rng.choice(spins @ u1 / math.sqrt(n_v), 128 * 8), reps=8, rng=rng)["chi_v"].mean())

    def peak(ws, ys):
        ws, ys = np.asarray(ws), np.asarray(ys); o = np.argsort(ws); ws, ys = ws[o], ys[o]; i = int(np.clip(np.argmax(ys), 1, ws.size - 2))
        a, b, c = np.polyfit(ws[i - 1:i + 2], ys[i - 1:i + 2], 2); return float(-b / (2 * a)) if a < 0 else float(ws[i])

    coarse = [chain_chi(wt) for wt in np.arange(1.0, 1.36, 0.01)]
    wc0 = peak([c[0] for c in coarse], np.convolve([c[1] for c in coarse], np.ones(3) / 3, mode="same"))
    grid = np.arange(wc0 - half_width, wc0 + half_width + 1e-9, step); fw, fy, cy = [], [], []
    for wt in grid:
        W, u1, v1, w = machine(wt)
        model.W = torch.tensor(W, dtype=torch.float32); model.a = torch.zeros(n_v); model.b = torch.zeros(n_h)
        fs = [full_measure(model, X, torch.tensor(u1, dtype=torch.float32), torch.tensor(v1, dtype=torch.float32), gen, logistic=law == "logistic") for _ in range(reps)]
        fw.append(w); fy.append(float(np.mean([f["chi_v"] for f in fs]))); cy.append(chain_chi(wt)[1])
    wf, wch = peak(fw, fy), peak(fw, cy)
    return dict(delta=wf - wch, w_peak_sampler=wf, w_peak_chain=wch, grid=list(map(float, fw)), chi_sampler=fy, chi_chain=cy)
