"""Task e4-cascade: readers of a training row's cascade (the twomode records and this task's rows use the same columns).
Per data direction b (0 = the top eigenvector of <x x^T>, which on Fashion-MNIST is the data mean; 1, 2, 3 the next ones):
  pair index       mode{b}_sv_index (the W singular pair best aligned with direction b; rkm_collapse.checkpoint)
  w_b(t)           mode{b}_weff
  chi_b(t)         the connected visible susceptibility of that pair, N_v * chiabs_u{index+1}, at the chi checkpoints
  g_b(t)           the renormalized loop gain weff_p{j}^2 rhov_p{j} rhoh_p{j} of the pair (pairs p are W's top pairs at the checkpoint)
Readings: the update of chi_b's maximum (t_peak_b) and w_b there (w_peak_b), the first update with g_b >= 1 (t_gain_b), the heat
sigma_lin / sigma_lin(0) (sig_sigma_lin) and Q / Q0 (sig_dE_h) along the row.
"""
from __future__ import annotations
import csv, gzip, json
from pathlib import Path
import numpy as np


def load(run):
    run = Path(run)
    f = run / "metrics.csv"
    op = open if f.exists() else gzip.open
    f = f if f.exists() else run / "metrics.csv.gz"
    with op(f, "rt") as fh:
        rows = list(csv.DictReader(fh))
    keys = rows[0].keys()
    M = {k: np.array([float(r[k]) if r[k] not in ("", "None") else np.nan for r in rows]) for k in keys}
    cfg = json.load(open(run / "config.json"))
    return M, cfg


def smooth(y, k=5):
    y = np.asarray(y, float); out = np.full_like(y, np.nan)
    for i in range(len(y)):
        lo, hi = max(0, i - k // 2), min(len(y), i + k // 2 + 1); seg = y[lo:hi]; seg = seg[np.isfinite(seg)]
        out[i] = seg.mean() if seg.size else np.nan
    return out


def mode_series(M, nv, b):
    """per checkpoint: the pair index of direction b, its w_eff, its chi (connected, visible, x N_v), its gain g (pairs 1-8)."""
    fin = np.isfinite(M.get("chiabs_u1", M["step"] * np.nan))
    idx = M[f"mode{b}_sv_index"].astype(int)
    w = M[f"mode{b}_weff"]; al = M[f"mode{b}_align"]
    chi = np.full(len(idx), np.nan); g = np.full(len(idx), np.nan); e = np.full(len(idx), np.nan)
    for i, j in enumerate(idx):
        c = f"chiabs_u{j + 1}"
        if c in M and np.isfinite(M[c][i]):
            chi[i] = M[c][i] * nv
        if f"weff_p{j + 1}" in M and np.isfinite(M[f"weff_p{j + 1}"][i]):
            g[i] = M[f"weff_p{j + 1}"][i] ** 2 * M[f"rhov_p{j + 1}"][i] * M[f"rhoh_p{j + 1}"][i]
            e[i] = M[f"e_p{j + 1}"][i]
    return dict(step=M["step"], idx=idx, w=w, align=al, chi=chi, g=g, e=e, fin=fin)


def readings(run, n_dirs=4, smooth_k=5, t_min=None):
    M, cfg = load(run); nv = cfg.get("n_v") or len(json.load(open(Path(run) / "config.json")).get("x", [])) 
    out = dict(id=cfg.get("id"), steps=float(M["step"][-1]))
    sl = M.get("sig_sigma_lin"); Qh = M.get("sig_dE_h")
    fin = np.isfinite(sl) if sl is not None else None
    out["slin0"] = float(sl[fin][0]); out["Q0"] = float(Qh[fin][0])
    dirs = []
    prev_peak = 0
    for b in range(n_dirs):
        S = mode_series(M, nv, b)
        ok = np.isfinite(S["chi"]) & (S["step"] >= (t_min or 0))
        st = S["step"][ok]; chi_s = smooth(S["chi"][ok], smooth_k)
        d = dict(b=b)
        if ok.sum() > 5:
            i = int(np.nanargmax(chi_s)); d.update(t_peak=float(st[i]), chi_peak=float(chi_s[i]), w_peak=float(S["w"][ok][i]), align_peak=float(S["align"][ok][i]),
                                                   pair_peak=int(S["idx"][ok][i]))
            gk = S["g"][ok]; cr = np.where(gk >= 1.0)[0]
            d["t_gain"] = float(st[cr[0]]) if cr.size else None
            d["w_end"] = float(S["w"][ok][-1]); d["align_end"] = float(S["align"][ok][-1]); d["e_end"] = float(S["e"][ok][-1])
        dirs.append(d)
    out["dirs"] = dirs
    st = M["step"][fin]
    out["heat"] = dict(step=st.tolist(), slin=(sl[fin] / out["slin0"]).tolist(), Q=(Qh[fin] / out["Q0"]).tolist(), e_tot=M["e_tot"][fin].tolist())
    return out


if __name__ == "__main__":
    import sys
    for r in sys.argv[1:]:
        o = readings(r)
        print(o["id"], "steps", o["steps"])
        for d in o["dirs"]:
            print("  ", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
