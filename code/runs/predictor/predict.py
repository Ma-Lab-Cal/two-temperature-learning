"""Task e4-held-out-test set: the combined revised predictor, one machine and one seed per call, from the machine's initial couplings, its two noise
levels, its training rate and its data only (nothing from any training row of the machine).

Pieces (each imported unchanged from the task that built it):
  sigma_0          development set (pred_theory.heat_init: the Onsager law with the mode back-flow factor, theory_lg), per seed
  hidden pattern   e4-th-hidden (th_hidden.flow: the per-unit learning flow from the seed's own W0, two passes, the model term from the
                   reduced chain, bulk 'evolving'; the pattern at any coupling by th_hidden.at_w)
  trajectory,      e4-th-peak (th_learn2.Learner2: the reduced learning dynamics, w(t), the visible bias field H_v, the per-bin hidden
  bias fields,     bias field H_k), the profile chain (th_learn2.ProfileChain) at the nominal bulk variances, the dense reader, and the
  peak, kink       kink estimator (the declared two-segment fit of 1 - c_v <m_v^2> - c_h <m_h^2> on the rows' checkpoint schedule);
                   optional step 4: th_predict.planted_offset (seed 0; probit and logistic machines only)
  k_e              e4-th-slope (ts_predict.predict_k_e, version 3: the K-mode learning flow to e = 0.2, the adiabatic per-unit heat)
The one change of composition: in the profile chain the hidden pattern at each coupling is the e4-th-hidden flow's pattern, averaged over the
Learner2 bins of the same units (bins of |z_j|, the initial projection; units sign-aligned with z_j) instead of Learner2's own profile
(HIDDEN = "flow"; HIDDEN = "learner2" reproduces th_predict.predict2 exactly). Chosen on the development data: report section 2.
Reference (the development set's declared theory, tier A, not the predictor): the field-free chain with the Gaussian hidden pattern and the declared heat
theory's k_e, w_c.

Usage: python predict.py OUT_DIR MACHINES.json NAME:SEED [NAME:SEED ...] [--parts all|first|ke|cal|ref] [--hidden flow|learner2]
One JSON per job: OUT_DIR/<NAME>_s<SEED>_<part>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as RQ  # noqa: E402
import pred_theory as T  # noqa: E402
from experiments import pred_data as BD  # noqa: E402
import theory_lg as LG  # noqa: E402
import th_hidden as H  # noqa: E402
import th_predict as P2  # noqa: E402
from th_learn2 import Learner2  # noqa: E402
from pred_measure import two_segment_fit  # noqa: E402
import ts_predict as TS  # noqa: E402

RATE = 1.2750000000000002e-05 * 0.1
SIGMA0 = 1e-3
BETA = 0.1
SQ2PI = math.sqrt(2 / math.pi)
DATA = Path(os.environ.get("E4B2_DATA", HERE.parents[1] / "data"))
H.FAST = True                     # identical to the quadrature to six decimals (e4-th-hidden results/fast_check.txt)
HIDDEN = "flow"
W_COARSE = np.round(np.arange(0.40, 1.501, 0.02), 3)
W_GRID_REF = np.round(np.arange(0.90, 1.5005, 0.001), 4)


# --------------------------------------------------------------------------------------------------------------------------------------
# inputs, exactly as the training row draws them
# --------------------------------------------------------------------------------------------------------------------------------------
def inputs(m, seed):
    nv, nh = m["n_v"], m["n_h"]
    if m["circuit"]:
        from experiments import e4_rkm_collapse as C
        mod = C.make_rkm(nv, nh, seed, "cpu", dict(C.SETTING)); ch = RQ.chain_of(mod)
        W0 = ch.W.double().numpy().copy()
        kh = ch.gain_h().double().numpy().copy(); kv = ch.gain_v().double().numpy().copy()
        return dict(W0=W0, g_h=float(kh.mean()), g_v=float(kv.mean()), circuit=dict(beta=ch.beta, g_leak=ch.g_leak), law="probit",
                    k_h=kh, k_v=kv, bh=SQ2PI * float(kh.mean()), bv=SQ2PI * float(kv.mean()))
    mod = rkm.ProbitRBM(nv, nh, SIGMA0, seed, BETA); mod.set_betas(BETA * m["y"], BETA / m["y"])
    W0 = mod.W.double().numpy().copy()
    bh, bv = T.unit_betas(m["law"], nv, nh, SIGMA0, BETA * m["y"], BETA / m["y"])
    if m["law"] == "logistic":
        k_h, k_v = np.full(nh, SQ2PI * mod.g_h), np.full(nv, SQ2PI * mod.g_v)
    else:
        k_h, k_v = np.full(nh, mod.g_h), np.full(nv, mod.g_v)
    return dict(W0=W0, g_h=float(mod.g_h), g_v=float(mod.g_v), circuit=None, law=m["law"], k_h=k_h, k_v=k_v, bh=bh, bv=bv)


def spins_of(m):
    return np.load(DATA / f"{m['dataset']}.npz")["spins"]


def v_nominal(I, m):
    lam2 = np.linalg.svd(I["W0"], compute_uv=False) ** 2
    return (2 / math.pi) * I["g_h"] ** 2 * lam2.sum() / m["n_h"], (2 / math.pi) * I["g_v"] ** 2 * lam2.sum() / m["n_v"]


# --------------------------------------------------------------------------------------------------------------------------------------
# sigma_0 and the reference temperatures (development set, unchanged)
# --------------------------------------------------------------------------------------------------------------------------------------
def heat0(m, I):
    lam2 = np.linalg.svd(I["W0"], compute_uv=False) ** 2
    h = T.heat_init(m["law"], I["bh"], I["bv"], lam2, m["n_v"], m["n_h"])
    return dict(sigma0=h["sigma0"], sigma_lin0=h["sigma_lin0"], Q0=h["Q0"], V_h_sc=h["V_h"], V_v_sc=h["V_v"],
                w_c_sc=T.w_c(m["law"], h["V_h"], h["V_v"]), w_c_nominal=T.w_c(m["law"], m["V_h"], m["V_v"]),
                sv1_init=float(math.sqrt(lam2[0])), w_init=float(math.sqrt(I["bh"] * I["bv"] * lam2[0])))


# --------------------------------------------------------------------------------------------------------------------------------------
# the hidden pattern: e4-th-hidden's flow (predict_from_W0 without its own chain)
# --------------------------------------------------------------------------------------------------------------------------------------
def hidden_flow(m, W0, spins):
    u, mrows = H.visible_pattern(spins); xi = u * math.sqrt(m["n_v"])
    f1 = H.flow(m, W0, spins, w_stop=1.45, bulk="evolving")
    eta1 = H.at_w(f1, 1.15)
    mm2, tab = H.model_m2_from_chain(m, xi, eta1, mrows, W_COARSE)
    f2 = H.flow(m, W0, spins, w_stop=1.45, model_m2=mm2, bulk="evolving")
    return f2


def flow_summary(f):
    ws = np.array([p["w"] for p in f["path"]]); ts = np.array([p["t_updates"] for p in f["path"]]); ks = np.array([p["kurt"] for p in f["path"]])
    return dict(w=ws.tolist(), t=ts.tolist(), kurt=ks.tolist(), kurt_c0=f["kurt_c0"], a0_rms=f["a0_rms"])


# --------------------------------------------------------------------------------------------------------------------------------------
# the first transition and the kink: th_predict.predict2 with the hidden pattern from the flow
# --------------------------------------------------------------------------------------------------------------------------------------
def predict2h(law, n_v, n_h, tau, V_h, V_v, W0, g_h, g_v, rate, spins, circuit=None, seed=0, reps=16, w_step=0.001, w_hi=1.45, var="marg",
              V_chain=None, flow=None, ablation=False):
    """th_predict.predict2, line for line, except that with flow given the chain's hidden pattern at each w is the flow's (binned on the
    Learner2 bins of the same units). flow=None reproduces predict2 (ablation=False)."""
    xi, _ = BD.visible_pattern(spins); m0 = spins @ xi / n_v
    L = Learner2(law, n_v, n_h, tau, V_h, V_v, g_h, g_v, W0, rate, spins, xi, var=var, circuit=circuit, V_chain=V_chain)
    tr = L.run(seed=seed, w_stop=w_hi + 0.01)
    w_top = float(tr["w"].max()); w_hi = min(w_hi, w_top)
    W = np.round(np.concatenate([np.arange(0.60, 0.9499, 0.01), np.arange(0.95, w_hi + 1e-9, w_step)]), 4)
    W = W[W >= tr["w"][0]]
    rng = np.random.default_rng(1000 + seed)
    nb = L.wk.size; cnt = np.bincount(L.bin_of, minlength=nb).astype(float)
    variants = ("bias", "nobias") if ablation else ("bias",)
    C = {v: dict(cv=[], ch=[], m2v=[], m2h=[]) for v in variants}; T_of_w, kurt, kurt_bin, kurt_L = [], [], [], []
    for w in W:
        ph, Hk, Hv, tt = P2._interp_rec(tr, w); T_of_w.append(tt); kurt_L.append(float(L.wk @ ph ** 4))
        if flow is not None:
            eta = np.asarray(H.at_w(flow, w)) * L.sign
            pb = np.bincount(L.bin_of, weights=eta, minlength=nb) / cnt
            ph = pb / math.sqrt(float(L.wk @ pb ** 2))
            kurt.append(float((eta ** 4).mean() / (eta ** 2).mean() ** 2))
        else:
            kurt.append(float(L.wk @ ph ** 4))
        kurt_bin.append(float(L.wk @ ph ** 4))
        r_ = reps if w >= 0.95 else 2
        for v in variants:
            x0 = rng.choice(m0, 128 * r_, replace=True)
            o = L.pc.measure(w, ph, L.wk, Hk if v == "bias" else 0 * Hk, Hv if v == "bias" else 0.0, x0, reps=r_, rng=rng)
            C[v]["cv"].append(np.resize(o["chi_v"], reps)); C[v]["ch"].append(np.resize(o["chi_h"], reps))
            C[v]["m2v"].append(o["m2_v"].mean()); C[v]["m2h"].append(o["m2_h"].mean())
    T_of_w = np.array(T_of_w); kurt = np.array(kurt)
    lam2 = np.linalg.svd(W0, compute_uv=False) ** 2
    bh, bv = SQ2PI * g_h, SQ2PI * g_v
    c_v, c_h, Q0 = LG.coefficients(law, bh, bv, lam2, n_v, n_h, kind="gauss")
    out = dict(V_chain=list(L.V_chain), c_v=float(c_v), c_h=float(c_h), w0=float(tr["w"][0]), r0=L.r0,
               traj={k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in tr.items() if k in ("t", "w", "Hv", "e", "mv", "mh", "chi_v", "chi_h", "kurt_h", "Hh_proj")},
               curve=dict(w=W.tolist(), t=T_of_w.tolist(), kurt_h=kurt.tolist(), kurt_h_binned=kurt_bin, kurt_h_learner2=kurt_L))
    win = W >= 0.95
    for v in variants:
        cv = np.array(C[v]["cv"]); ch = np.array(C[v]["ch"]); m2v = np.array(C[v]["m2v"]); m2h = np.array(C[v]["m2h"])
        iv = [int(np.argmax(np.where(win, cv[:, j], -1))) for j in range(reps)]; ih = [int(np.argmax(np.where(win, ch[:, j], -1))) for j in range(reps)]
        w_peak = float(np.mean(W[iv])); t_peak = float(np.interp(w_peak, W, T_of_w))
        tt = np.arange(0, int(1.5 * t_peak) + 1); ww = np.interp(tt, T_of_w, W, left=W[0])
        dense = np.cumsum(ww >= P2.W_ON) > 0; sel = dense | (tt % 10 == 0); wc_ = ww[sel]
        q = c_v * np.interp(wc_, W, m2v) + c_h * np.interp(wc_, W, m2h)
        fit = two_segment_fit(wc_, 1.0 - q)
        sfx = "" if v == "bias" else "_nobias"
        out.update({f"w_peak{sfx}": w_peak, f"w_peak_sd{sfx}": float(np.std(W[iv], ddof=1)), f"chi_v{sfx}": float(np.mean([cv[i, j] for j, i in enumerate(iv)])),
                    f"chi_h{sfx}": float(np.mean([ch[i, j] for j, i in enumerate(ih)])), f"t_peak{sfx}": t_peak, f"w_kink{sfx}": fit["breakpoint"] if fit else None,
                    f"kurt_h_peak{sfx}": float(np.interp(w_peak, W, kurt)), f"w_peak_h{sfx}": float(np.mean(W[ih]))})
        out["curve"][f"chi_v{sfx}"] = cv.mean(1).tolist(); out["curve"][f"chi_h{sfx}"] = ch.mean(1).tolist(); out["curve"][f"m2_v{sfx}"] = m2v.tolist(); out["curve"][f"m2_h{sfx}"] = m2h.tolist()
    out["ratio"] = out["chi_h"] / out["chi_v"]
    top = int(np.argmax(tr["w"])) + 1
    out["Hv_peak"], out["Hh_peak"] = float(np.interp(out["w_peak"], tr["w"][:top], tr["Hv"][:top])), float(np.interp(out["w_peak"], tr["w"][:top], tr["Hh_proj"][:top]))
    return out


def first(m, seed, I, spins, hidden=None):
    hidden = hidden or HIDDEN
    t0 = time.time()
    f = hidden_flow(m, I["W0"], spins) if hidden == "flow" else None
    t1 = time.time()
    r = predict2h(I["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], I["W0"], I["g_h"], I["g_v"], RATE, spins, circuit=I["circuit"], seed=seed,
                  V_chain=v_nominal(I, m), flow=f)
    if f is not None:
        fs = flow_summary(f); r["flow"] = fs
        r["step_peak_flow"] = float(np.interp(r["w_peak"], fs["w"], fs["t"]))
        r["kurt_h_peak_flow"] = H.kurt_at(f, r["w_peak"])
    r["hidden"] = hidden; r["seconds_flow"] = t1 - t0; r["seconds"] = time.time() - t0
    return r


def calibration(m, I, spins, seed=0):
    t0 = time.time()
    if m["circuit"]:
        return dict(delta=0.0, applied=False, note="circuit: step 4 not valid as built (e4-th-peak section 5)")
    c = P2.planted_offset(I["law"], m["n_v"], m["n_h"], m["tau"], m["y"], I["W0"], I["g_h"], I["g_v"], spins, V_chain=v_nominal(I, m), seed=seed)
    c["applied"] = True; c["seconds"] = time.time() - t0
    return c


def k_e(m, seed, I, spins):
    t0 = time.time()
    circ = (I["circuit"]["beta"], I["circuit"]["g_leak"]) if I["circuit"] else None
    r = TS.predict_k_e(I["law"], I["W0"], I["k_h"], I["k_v"], spins, rate=RATE, circuit=circ, seed=seed)
    out = {k: (v if not isinstance(v, np.ndarray) else None) for k, v in r.items() if k not in ("W", "a", "b")}
    for k, v in list(out.items()):
        if isinstance(v, (np.floating, np.integer)):
            out[k] = v.item()
        if isinstance(v, (list, tuple)):
            out[k] = [float(x) for x in v]
    out["seconds"] = time.time() - t0
    return out


def reference(m, seed, I, spins):
    """the development set's declared theory (tier A) on this machine: the field-free chain with the Gaussian hidden pattern, its w_peak, chi_v, chi_h,
    ratio and s at e = 0.2, and the declared heat theory's k_e and w_c at this seed's W0 (pred_predict.predict, tier A, one seed)."""
    t0 = time.time()
    xi, u = BD.visible_pattern(spins); m0 = spins @ xi / m["n_v"]; eta = BD.hidden_pattern(m["n_h"])
    tr = T.transition(m["law"], m["n_v"], m["n_h"], m["tau"], m["V_h"], m["V_v"], xi, eta, m0, W_GRID_REF, reps=16, var="marg", reader="dense", seed=seed)
    tr = {k: v for k, v in tr.items() if k != "curves"}
    lam2 = np.linalg.svd(I["W0"], compute_uv=False) ** 2; ke = None
    if tr.get("s_e02"):
        vals, wts = T.group(xi, 120)
        r_, qv, qh, p0, t = T.heat_at_e2(m["law"], I["bh"], I["bv"], lam2, m["n_v"], m["n_h"], 0.2, tr["s_e02"], T._Pat(vals, wts), "gauss")
        ke = (1 - r_) / 0.2
    return dict(transition=tr, k_e=ke, seconds=time.time() - t0)


PARTS = dict(first=first, ke=k_e)


def run_job(out_dir, mach, name, seed, part, hidden):
    m = dict(mach[name]); out = Path(out_dir) / f"{name}_s{seed}_{part}.json"
    if out.exists():
        return
    I = inputs(m, seed); S = spins_of(m); t0 = time.time()
    rec = dict(machine=name, seed=seed, part=part, spec=m, started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    rec["heat0"] = heat0(m, I)
    if part == "first":
        rec["first"] = first(m, seed, I, S, hidden)
    elif part == "ke":
        rec["ke"] = k_e(m, seed, I, S)
    elif part == "cal":
        rec["cal"] = calibration(m, I, S, seed=0)
    elif part == "ref":
        rec["ref"] = reference(m, seed, I, S)
    elif part == "heat0":
        pass
    rec["seconds"] = time.time() - t0; rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = out.with_suffix(".tmp"); json.dump(rec, open(tmp, "w")); tmp.rename(out)
    msg = f"{name}:{seed} {part} {rec['seconds']:.0f}s sigma0 {rec['heat0']['sigma0']:.5g}"
    if part == "first":
        f = rec["first"]; msg += f" w* {f['w_peak']:.4f} kink {f['w_kink']:.4f} chi_v {f['chi_v']:.3f} chi_h {f['chi_h']:.3f} ratio {f['ratio']:.3f} kurt {f['kurt_h_peak']:.3f} t* {f['t_peak']:.0f}"
    if part == "ke":
        msg += f" k_e {rec['ke']['k_e']:.4f} update {rec['ke']['update']:.0f}"
    if part == "cal":
        msg += f" delta {rec['cal']['delta']:+.4f}"
    print(msg, flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out_dir"); ap.add_argument("machines"); ap.add_argument("jobs", nargs="+")
    ap.add_argument("--part", default="first", choices=["first", "ke", "cal", "ref", "heat0"]); ap.add_argument("--hidden", default=HIDDEN, choices=["flow", "learner2"])
    a = ap.parse_args()
    torch.set_num_threads(1)
    mach = json.load(open(a.machines)); Path(a.out_dir).mkdir(parents=True, exist_ok=True)
    for j in a.jobs:
        name, seed = j.split(":")
        run_job(a.out_dir, mach, name, int(seed), a.part, a.hidden)


if __name__ == "__main__":
    main()
