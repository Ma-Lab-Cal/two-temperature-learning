"""Task e4-held-out-predict: the measured readings of every training row, by the readers declared in declared.json (fixed before the rows).

Per row (metrics.csv of experiments/pred_train.py; the chi checkpoints are the rows with chiabs_u1):
  window   the first transition's window (experiments/e4_rkm_bachtis.first_window on the full visible chi N_v chi_u1 with u1's best data mode;
           first_mode = the mean mode 0): from u1 aligning with the data mean for 3 checkpoints to the first point where chi has fallen below
           0.5 of its running maximum after that maximum exceeded 3 x the base
  chi_v    max over the window of the connected visible chi N_v chiabs_u1 (the dense reader, experiments/e4_fss_mnist28.layer_reading)
  chi_h    max over the window of N_h chiabsh_u1; ratio chi_h / chi_v
  w_peak   weff_u1 at the visible maximum (the onset coupling)
  sigma0   mean of sig_sigma_per_spin over the first five chi checkpoints (part3 running_example.py); sigma_lin0 likewise
  k_e      (1 - sigma_lin / sigma_lin0) / e_tot at the first chi checkpoint with e_tot >= 0.2 (the general-2t branch's secant)
  kink     the continuous two-segment fit of sigma_lin / sigma_lin0 against weff_u1 on the chi checkpoints with step <= 1.5 x the step of the
           visible maximum (part3 running_example.py two_segment_fit): its breakpoint
Diagnostics (not scored): the fourth moments of the top singular vectors at the visible maximum (kurt_v1, kurt_h1), u1's overlap with the
a-priori visible pattern, the slaving ratio s = mh_p1 / mv_p1 at the k_e checkpoint, the per-chain time-mean connected forms (chiabs_p1).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def first_window(chi, best_mode, first_mode=0, hold=3, rise=3.0, fall=0.5):
    """experiments/e4_rkm_bachtis.first_window, copied unchanged."""
    n = chi.size; inside = np.zeros(n, dtype=bool)
    if n < hold + 2:
        return inside
    start = None
    for t in range(n - hold + 1):
        if all(best_mode[t:t + hold] == first_mode):
            start = t; break
    if start is None:
        return inside
    base = float(np.nanmedian(chi[:5])); run_max = -np.inf
    for t in range(start, n):
        if best_mode[t] != first_mode:
            break
        if run_max > rise * base and chi[t] < fall * run_max:
            break
        inside[t] = True
        run_max = max(run_max, chi[t])
    return inside


def two_segment_fit(x, y, min_pts=4):
    """part3 running_example.py two_segment_fit, copied unchanged."""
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


def read_row(d):
    d = Path(d); cfg = json.load(open(d / "config.json")); M = pd.read_csv(d / "metrics.csv") if (d / "metrics.csv").exists() else pd.read_csv(d / "metrics.csv.gz")
    nv, nh = cfg["n_v"], cfg["nh"]; n = nv + nh
    c = M.dropna(subset=["chiabs_u1"]).reset_index(drop=True)
    chi_full = c.chi_u1.values * nv; best = c.best_mode_u1.values.astype(int)
    win = first_window(chi_full, best, 0)
    if not win.any():
        win = np.ones(len(c), bool); win_ok = False
    else:
        win_ok = True
    idx = np.where(win)[0]
    cv = c.chiabs_u1.values * nv; ch = c.chiabsh_u1.values * nh
    i = idx[np.argmax(cv[idx])]; ih = idx[np.argmax(ch[idx])]
    out = dict(id=d.name, n_v=nv, n_h=nh, window_ok=win_ok, n_checkpoints=int(len(c)), n_window=int(win.sum()), last_step=int(c.step.values[-1]),
               chi_v=float(cv[i]), chi_h=float(ch[ih]), ratio=float(ch[ih] / cv[i]), w_peak=float(c.weff_u1.values[i]), step_peak=int(c.step.values[i]),
               w_peak_h=float(c.weff_u1.values[ih]), chi_h_at_vpeak=float(ch[i]),
               kurt_v1=float(c.kurt_v1.values[i]), kurt_h1=float(c.kurt_h1.values[i]), align_xi=float(c.align_xi.values[i]), align_mean=float(c.align_u1.values[i]),
               chitm_v=float(np.nanmax(c.chiabs_p1.values[idx])), chitm_h=float(np.nanmax(c.chiabsh_p1.values[idx])),
               dw_per_checkpoint=float(np.median(np.diff(c.weff_u1.values[idx]))) if len(idx) > 2 else None)
    sl = c.sig_sigma_lin_cv.values; q0 = float(np.nanmean(sl[:5]))
    out["sigma0"] = float(np.nanmean(c.sig_sigma_per_spin.values[:5])); out["sigma_lin0"] = q0 / n
    out["sigma0_se"] = float(np.nanmean(c.sig_sigma_per_spin_se.values[:5])) if "sig_sigma_per_spin_se" in c else None
    e = c.e_tot.values; ok = np.where(e >= 0.2)[0]
    if ok.size:
        j = ok[0]
        out.update(k_e=float((1 - sl[j] / q0) / e[j]), e_at_ke=float(e[j]), w_at_ke=float(c.weff_u1.values[j]), step_at_ke=int(c.step.values[j]),
                   s_at_ke=float(c.mh_p1.values[j] / c.mv_p1.values[j]) if c.mv_p1.values[j] > 0 else None)
    else:
        out["k_e"] = None
    sel = c.step.values <= 1.5 * out["step_peak"]
    kk = two_segment_fit(c.weff_u1.values[sel], sl[sel] / q0)
    out["kink"] = kk; out["w_kink"] = kk["breakpoint"] if kk else None
    out["chi_curve"] = dict(step=c.step.values.tolist(), w=c.weff_u1.values.tolist(), chi_v=cv.tolist(), chi_h=ch.tolist(), e_tot=e.tolist(), sig_lin_rel=(sl / q0).tolist())
    return out


if __name__ == "__main__":
    for d in sys.argv[1:]:
        r = read_row(d); r.pop("chi_curve")
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "kink"}), r["kink"])
