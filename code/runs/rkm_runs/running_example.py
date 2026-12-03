"""The running example (binarized MNIST 14x14, N_v 196, N_h 784, r 4) and its companions (14x14 r 1; 7x7 r 1, 4, 16) on the RKM
(circuit arm `paper`) against the two-temperature RBM at the RKM's temperatures (`rbm_y1`, tau = sqrt(r)) and the other temperature
ratios of the general grid (rbm_y0p25, rbm_y4, rbm_1t). Reads results/general2t_curves/ (extracted by extract_general2t.py from the
unlanded branch scout/clln-e4-general-2t) and the branch's analysis.json cells (onset, entropy produced, probe).

Readings, per run, then mean and standard error over the three seeds:
  tau_gain      ratio of the layers' mean link gains, gain_h_mean / gain_v_mean (the temperature ratio against the network energy,
                tau = T_v / T_h), at the init, at the visible connected peak and at the end; the per-node spread gain_*_cv
  peaks         connected within-well susceptibilities N_v chiabs_u1 and N_h chiabsh_u1 at the first local peak of the visible one
                (the general-2t reader: smooth3, first local maximum above half the top); their ratio; w_eff and update at the peak
  c_v, c_h      peak / sqrt(own layer size) (the own-size constant; the branch's analysis divided chiabs_u1 without the N factor)
  sigma0        entropy production per spin and sweep at the init (mean of the first five checkpoints), total and linearized (cv)
  k_e           the heat-law secant (1 - Q/Q0) / e_tot at the first checkpoint with e_tot >= 0.2 (the branch's definition)
  kink          continuous two-segment fit of the linearized heat flow against w_eff on the updates [0, 1.5 x the peak update]
                (rkm_noneq.two_segment_fit): breakpoint, slopes, z of the slope change
Output: results/running_example.json and results/running_example.md
"""
import json, math
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]
CUR = HERE / "results" / "general2t_curves"
CELLS = json.load(open("context/code/branches/scout/clln-e4-general-2t/results/e4_general_2t/analysis.json"))["cells"]


def smooth3(y):
    y = np.asarray(y, float); out = y.copy()
    out[1:-1] = (y[:-2] + y[1:-1] + y[2:]) / 3.0
    return out


def first_peak(y):
    y = smooth3(y); top = np.nanmax(y)
    for i in range(1, y.size - 1):
        if y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] >= 0.5 * top:
            return i
    return int(np.nanargmax(y))


def two_segment_fit(x, y, min_pts=4):
    o = np.argsort(x); x = np.asarray(x)[o]; y = np.asarray(y)[o]; n = x.size
    if n < 2 * min_pts:
        return None
    best = None
    for i in range(min_pts, n - min_pts):
        xb = x[i]; A = np.vstack([np.ones(n), x - xb, np.maximum(x - xb, 0)]).T
        cc, *_ = np.linalg.lstsq(A, y, rcond=None); ss = float(((A @ cc - y) ** 2).sum())
        if best is None or ss < best[0]:
            best = (ss, xb, cc, A)
    ss, xb, cc, A = best
    s2 = ss / max(n - 3, 1); cov = s2 * np.linalg.inv(A.T @ A); se = math.sqrt(max(cov[2, 2], 0.0))
    return dict(breakpoint=float(xb), slope_before=float(cc[1]), slope_after=float(cc[1] + cc[2]), z_change=float(cc[2] / se) if se > 0 else float("nan"))


def read_run(name):
    df = pd.read_csv(CUR / f"{name}.csv.gz"); cfg = json.load(open(CUR / f"{name}.config.json"))
    nv, nh = cfg["n_v"], cfg["nh"]
    out = dict(run=name, n_v=nv, n_h=nh)
    g = df.dropna(subset=["gain_h_mean"])
    out["tau_gain_init"] = float(g.gain_h_mean.iloc[0] / g.gain_v_mean.iloc[0]); out["tau_gain_end"] = float(g.gain_h_mean.iloc[-1] / g.gain_v_mean.iloc[-1])
    out["gain_cv_h_init"], out["gain_cv_v_init"] = float(g.gain_h_cv.iloc[0]), float(g.gain_v_cv.iloc[0])
    out["gain_cv_h_end"], out["gain_cv_v_end"] = float(g.gain_h_cv.iloc[-1]), float(g.gain_v_cv.iloc[-1])
    c = df.dropna(subset=["chiabs_u1"]).reset_index(drop=True)
    i = first_peak(c.chiabs_u1.values)
    out.update(peak_step=int(c.step[i]), w_at_peak=float(c.weff_u1[i]), chi_v=float(c.chiabs_u1[i] * nv), chi_h=float(c.chiabsh_u1[i] * nh))
    out["chi_h_over_chi_v"] = out["chi_h"] / out["chi_v"]; out["c_v"] = out["chi_v"] / math.sqrt(nv); out["c_h"] = out["chi_h"] / math.sqrt(nh)
    gi = g.iloc[(g.step - out["peak_step"]).abs().argmin()]
    out["tau_gain_at_peak"] = float(gi.gain_h_mean / gi.gain_v_mean)
    e = df.dropna(subset=["e_tot", "sig_sigma_lin_cv"]).reset_index(drop=True); n = nv + nh
    sl = e.sig_sigma_lin_cv.values; q0 = float(np.nanmean(sl[:5]))
    out["sigma0_per_spin"] = float(np.nanmean(e.sig_sigma_per_spin.values[:5])); out["sigma_lin0_per_spin"] = q0 / n
    ok = np.where(e.e_tot.values >= 0.2)[0]
    out["k_e"] = float((1 - sl[ok[0]] / q0) / e.e_tot.values[ok[0]]) if (abs(q0 / n) > 1e-3 and ok.size) else None
    sel = e[e.step <= 1.5 * out["peak_step"]]
    out["kink"] = two_segment_fit(sel.weff_u1.values, sel.sig_sigma_lin_cv.values / q0) if abs(q0 / n) > 1e-3 else None
    out["flips_end_over_init"] = float(df.flips_per_sweep.dropna().iloc[-1] / df.flips_per_sweep.dropna().iloc[:5].mean())
    out["sigma_end_over_init"] = float(e.sig_sigma_per_spin.values[-1] / out["sigma0_per_spin"])
    return out


def ms(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    if v.size == 0:
        return None
    return dict(mean=float(v.mean()), se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0, n=int(v.size), vals=v.tolist())


SHAPES = {"m14_h784": ("mnist14", 784), "m14_h196": ("mnist14", 196), "m7_h49": ("mnist7", 49), "m7_h196": ("mnist7", 196), "m7_h784": ("mnist7", 784)}
ARMS = ["paper", "rbm_y1", "rbm_y0p25", "rbm_y4", "rbm_1t"]
res = {}
for sh, (ds, nh) in SHAPES.items():
    for arm in ARMS:
        runs = [f"{ds}_{arm}_nh{nh}_s{s}" for s in (0, 1, 2)]
        if not (CUR / f"{runs[0]}.csv.gz").exists():
            continue
        rr = [read_run(r) for r in runs]
        cell = CELLS.get(f"{sh}|{arm}", {})
        agg = {k: ms([r[k] for r in rr]) for k in rr[0] if isinstance(rr[0][k], (int, float)) and k not in ("n_v", "n_h")}
        agg["kink_breakpoint"] = ms([r["kink"]["breakpoint"] if r["kink"] else None for r in rr])
        agg["kink_z"] = ms([r["kink"]["z_change"] if r["kink"] else None for r in rr])
        for k in ("onset", "entropy_end", "probe_120k", "probe_30k", "recon_120k"):
            if k in cell:
                agg[k] = dict(mean=cell[k]["mean"], se=cell[k]["se"], n=cell[k]["n"])
        res[f"{sh}|{arm}"] = dict(n_v=rr[0]["n_v"], n_h=nh, runs=rr, agg=agg)

json.dump(res, open(HERE / "results" / "running_example.json", "w"), indent=1)


def f(a, k, p=3):
    x = a.get(k)
    return "-" if not x else f"{x['mean']:.{p}g} ({x['se']:.1g})"


L = ["| shape | arm | tau_gain init / peak / end | gain cv h, v end | chi_v | chi_h | chi_h/chi_v | c_v | c_h | w at peak | peak update | onset | sigma0/spin | k_e | kink w (z) | entropy | probe 120k |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
for k, v in res.items():
    a = v["agg"]; sh, arm = k.split("|")
    L.append(f"| {sh} | {arm} | {a['tau_gain_init']['mean']:.3f} / {a['tau_gain_at_peak']['mean']:.3f} / {a['tau_gain_end']['mean']:.3f} | "
             f"{a['gain_cv_h_end']['mean']:.2f}, {a['gain_cv_v_end']['mean']:.2f} | {f(a,'chi_v')} | {f(a,'chi_h')} | {f(a,'chi_h_over_chi_v')} | {f(a,'c_v')} | {f(a,'c_h')} | "
             f"{f(a,'w_at_peak')} | {f(a,'peak_step')} | {f(a,'onset')} | {f(a,'sigma0_per_spin')} | {f(a,'k_e')} | {f(a,'kink_breakpoint',4)} ({f(a,'kink_z',2)}) | {f(a,'entropy_end')} | {f(a,'probe_120k')} |")
(HERE / "results" / "running_example.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
