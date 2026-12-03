"""Task e4-cascade: the cascade readings of one training row (twomode records and this task's rows).
Per data direction b = 0 (the data mean), 1, 2 (the covariance modes; rkm_collapse modes):
  t_on[b]   the first chi checkpoint at which the renormalized loop gain of the pair aligned with b, g = weff_p^2 rhov_p rhoh_p, reaches 1
            (the twomode scouts' gain crossing), held for HOLD consecutive checkpoints, with the pair's overlap with b at least ALIGN_MIN and
            the pair not the one an earlier direction is aligned with at that checkpoint
  w_on[b]   mode{b}_weff at t_on[b]
  t_pk[b]   the maximum of the pair's connected visible susceptibility (x N_v, 5-point running mean) in [t_on / 1.5, 1.5 t_on]
  H_on[b]   sigma_lin / sigma_lin(0) (5-point running median) at t_on[b]; the heat step of direction b is H_on[b] - H_on[b+1]
  H_Q[b]    the same for the heat Q (sig_dE_h)
"""
from __future__ import annotations
import json, sys
import numpy as np
import e4c_read as R

HOLD = 3
ALIGN_MIN = 0.6


def runmed(y, k=5):
    y = np.asarray(y, float); out = np.full_like(y, np.nan)
    for i in range(len(y)):
        seg = y[max(0, i - k // 2):i + k // 2 + 1]; seg = seg[np.isfinite(seg)]
        out[i] = np.median(seg) if seg.size else np.nan
    return out


def measure(run, n_dirs=3):
    M, cfg = R.load(run); nv = cfg["n_v"]
    fin = np.isfinite(M["chiabs_u1"]) & np.isfinite(M["sig_sigma_lin"])
    st = M["step"][fin]
    H = runmed(M["sig_sigma_lin"][fin] / M["sig_sigma_lin"][fin][0]); HQ = runmed(M["sig_dE_h"][fin] / M["sig_dE_h"][fin][0])
    out = dict(id=cfg["id"], n_v=nv, n_h=cfg["nh"], steps_end=float(st[-1]), dirs=[])
    taken = []
    for b in range(n_dirs):
        S = R.mode_series(M, nv, b)
        g = S["g"][fin]; w = S["w"][fin]; chi = R.smooth(S["chi"][fin], 5); al = S["align"][fin]; idx = S["idx"][fin]
        ok = (g >= 1.0) & (al >= ALIGN_MIN)
        for ix in taken:
            ok &= idx != ix
        taken.append(idx)
        i_on = None
        for i in range(len(ok) - HOLD + 1):
            if ok[i:i + HOLD].all():
                i_on = i; break
        d = dict(b=b)
        if i_on is not None:
            t_on = float(st[i_on]); win = (st >= t_on / 1.5) & (st <= 1.5 * t_on)
            j = np.where(win)[0][np.nanargmax(chi[win])]
            d.update(t_on=t_on, w_on=float(w[i_on]), align_on=float(al[i_on]), t_pk=float(st[j]), chi_pk=float(chi[j]), w_pk=float(w[j]),
                     H_on=float(H[i_on]), HQ_on=float(HQ[i_on]))
        out["dirs"].append(d)
    out["H_end"] = float(H[-1]); out["HQ_end"] = float(HQ[-1])
    for k in (5000, 10000, 20000, 30000):
        i = np.searchsorted(st, k)
        if i < len(st):
            out[f"H_at_{k}"] = float(H[i]); out[f"HQ_at_{k}"] = float(HQ[i])
    return out


if __name__ == "__main__":
    res = [measure(r) for r in sys.argv[1:]]
    for o in res:
        s = f"{o['id']:42s}"
        for d in o["dirs"]:
            if "t_on" in d:
                s += f" | b{d['b']} on {d['t_on']:7.0f} w {d['w_on']:.3f} pk {d['t_pk']:7.0f} chi {d['chi_pk']:5.1f} H {d['H_on']:.3f}"
            else:
                s += f" | b{d['b']} none"
        print(s, f"| end {o['steps_end']:.0f} H {o['H_end']:.3f}")
