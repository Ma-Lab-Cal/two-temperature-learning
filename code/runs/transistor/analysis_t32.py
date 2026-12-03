"""Analysis of the 32-node rows (declarations D1 and D3): the SG13G2 latch rows against their chain twins and Part AU's PTM rows.

Paired readings at every physical checkpoint (every 500 updates, Part AU's latch-row cadence, 32 chains x 100 sweeps): the physical
estimator over (a) the chain estimator on the same W at 128 x 300 (metrics.csv, Part AU's pairing) and (b) the chain estimator at the same
32 x 100 (phys_chi.json chain_small_*). For the mismatch row the chain estimator carries the latches' measured node-referred offsets
(recomputed here from W_steps.npz). Writes results/t32/analysis.json and results/t32/tables.md.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("E4CF_RESULTS", "results/e4cf"))
REC = Path(os.environ.get("CLLN_EDGES_RESULTS", "results")) / "e4_rkm_physical"
sys.path.insert(0, str(HERE))
KEYS = ["chi_u1", "chih_u1", "flips", "sig_sigma_lin_cv"]


def load(d):
    rows = list(csv.DictReader(open(d / "metrics.csv")))
    M = {k: np.array([float(r[k]) if r.get(k, "") != "" else np.nan for r in rows]) for k in rows[0]}
    return M


def pc(d):
    p = d / "phys_chi.json"
    return json.load(open(p)) if p.exists() else []


def cos_walk(da, db):
    A = np.load(da / "W_steps.npz"); B = np.load(db / "W_steps.npz")
    sa, sb = list(A["steps"]), list(B["steps"]); W0 = A["W_init"]
    out = []
    for i, s in enumerate(sa):
        if s in sb and s >= 500:
            x = (A["W"][i] - W0).ravel(); y = (B["W"][sb.index(s)] - W0).ravel()
            out.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-300)))
    return dict(mean=float(np.mean(out)) if out else None, min=float(np.min(out)) if out else None, end=out[-1] if out else None, n=len(out))


def cross_step(M):
    w = M["weff_u1"]; s = M["step"]; ok = np.isfinite(w)
    i = np.argmax(w[ok] >= 1.0) if (w[ok] >= 1.0).any() else None
    return None if i is None else float(s[ok][i])


def plateau(M, key, n=5):
    v = M[key][np.isfinite(M[key])]
    return float(np.mean(v[-n:])) if v.size else None


def offset_chain_readings(d, steps, t_q, S, n_chains=128, n_sweeps=300):
    """The chain estimator with the offsets on the row's W at the given steps (the denominator of the mismatch row's pairing)."""
    os.environ["CLLN_EDGES_RESULTS"] = str(RES)
    import ladder as LD
    import torch
    from clln_edges import rkm_noneq as Q
    P = LD.P
    Z = np.load(d / "W_steps.npz"); st = list(Z["steps"]); cfg = json.load(open(d / "config.json"))
    n_v, n_h = cfg["n_v"], cfg["n_h"]
    D = P.get_data(n_v, S); spins = D["spins"].astype(np.float64)
    sig_h = (S["v0"] / 2) / math.sqrt(S["beta"] * n_v); sig_v = (S["v0"] / 2) / math.sqrt(S["beta"] * n_h)
    out = {}
    for s in steps:
        W = Z["W"][st.index(s)]; U, Sv, Vt = np.linalg.svd(W, full_matrices=False)
        ch = P.comparison_chain(W, np.zeros(n_v), np.zeros(n_h), S)
        ch.shift_h = -torch.as_tensor(t_q["h"], dtype=torch.float64) / sig_h; ch.shift_v = -torch.as_tensor(t_q["v"], dtype=torch.float64) / sig_v
        gen = torch.Generator().manual_seed(777 + s); idx = np.random.default_rng(3000 + s).choice(spins.shape[0], n_chains, replace=True)
        rec = Q.run_chain(ch, torch.as_tensor(spins[idx]), n_sweeps, gen, dirs_v=torch.as_tensor(U[:, :1]), dirs_h=torch.as_tensor(Vt[:1].T))
        burn = n_sweeps // 4
        mv = rec.mv[burn:, :, 0] / n_v; mh = rec.mh[burn:, :, 0] / n_h
        ent = Q.entropy_summary(rec, burn, n_v + n_h)
        out[s] = dict(chi_u1=float(n_v * mv.var()), chih_u1=float(n_h * mh.var()), flips=float(ent["flip_h"] * n_h + ent["flip_v"] * n_v), sig_sigma_lin_cv=float(ent["sigma_lin_cv"]))
    return out


def main():
    t32 = RES / "t32" / "runs"; an = dict(shapes={})
    for sh in ("24x8", "16x16", "8x24"):
        rec = {}
        dc, dp = t32 / f"chain_{sh}_s0", t32 / f"phys_latch_{sh}_s0"
        if not (dp / "metrics.csv").exists():
            continue
        Mc, Mp = load(dc), load(dp); P = pc(dp)
        steps = list(Mp["step"])
        pairs = {k: [] for k in KEYS}; pairs_small = {k: [] for k in KEYS}
        for e in P:
            s = e["step"]
            if s not in steps:
                continue
            i = steps.index(s)
            for k in KEYS:
                c = Mp[k][i]; p = e.get(k)
                if p is not None and np.isfinite(c) and c != 0:
                    pairs[k].append(p / c)
                cs = e.get(f"chain_small_{k}")
                if p is not None and cs:
                    pairs_small[k].append(p / cs)
        rec["paired_vs_chain_128x300"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for k, v in pairs.items() if v}
        rec["paired_vs_chain_same_32x100"] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for k, v in pairs_small.items() if v}
        rec["walk_cos_vs_chain_twin"] = cos_walk(dp, dc)
        rec["cross_step"] = dict(phys=cross_step(Mp), chain=cross_step(Mc))
        rec["plateau"] = dict(phys_row_chain_est={k: plateau(Mp, k) for k in ("chi_u1", "chih_u1")}, chain_twin={k: plateau(Mc, k) for k in ("chi_u1", "chih_u1")})
        au = []
        for s in (0, 1, 2):
            d = REC / "runs" / f"chain_{sh}_s{s}"
            if (d / "metrics.csv").exists():
                M = load(d); au.append({k: plateau(M, k) for k in ("chi_u1", "chih_u1")})
        rec["part_au_chain_range"] = {k: [min(a[k] for a in au), max(a[k] for a in au)] for k in ("chi_u1", "chih_u1")} if au else None
        dau = REC / "runs" / f"phys_latch_{sh}_s0"
        if (dau / "phys_chi.json").exists():
            rec["part_au_ptm_latch_row"] = "present"
        st = json.load(open(dp / "ngspice_stats.json")) if (dp / "ngspice_stats.json").exists() else {}
        rec["ngspice"] = st
        rec["energy"] = dict(E_vddc_per_update_J=float(np.nanmean(Mp.get("train_E_vddc_J", np.array([np.nan])))), E_clamped_per_update_J=float(np.nanmean(Mp.get("train_E_clamped_J", np.array([np.nan])))),
                             phys_E_per_sweep_J=[e.get("phys_E_per_sweep_J") for e in P])
        rec["steps_done"] = float(Mp["step"][-1])
        an["shapes"][sh] = rec
    # the mismatch row (D3)
    dm = t32 / "phys_latch_24x8_s0_mm1"
    if (dm / "metrics.csv").exists():
        sys.path.insert(0, str(HERE)); os.environ["CLLN_EDGES_RESULTS"] = str(RES)
        import ladder as LD
        S = dict(LD.P.SETTING); cfg = json.load(open(dm / "config.json")); S.update(cfg["setting"])
        t_q = LD.offsets_from_calib(str(RES / "calib" / "offsets_explicit_hand_tt27_n1000_s1.json"), 8, 24, "a")
        P = pc(dm); steps = [e["step"] for e in P]
        oc = offset_chain_readings(dm, steps, t_q, S)
        pairs = {k: [e[k] / oc[e["step"]][k] for e in P if e.get(k) is not None and oc[e["step"]][k]] for k in KEYS}
        Mm = load(dm)
        dtwin = RES / "ladder" / "runs" / "chain_24x8_s0_chainoff_t32"
        dtwin = dtwin if dtwin.exists() else RES / "t32" / "runs" / "chain_24x8_s0_chainoff_t32"
        rec = dict(paired_vs_chain_with_offsets_128x300={k: dict(mean=float(np.mean(v)), sd=float(np.std(v)), n=len(v)) for k, v in pairs.items() if v},
                   walk_cos_vs_chainoff_twin=cos_walk(dm, dtwin) if (dtwin / "W_steps.npz").exists() else None,
                   walk_cos_vs_nominal_latch_row=cos_walk(dm, t32 / "phys_latch_24x8_s0") if (t32 / "phys_latch_24x8_s0" / "W_steps.npz").exists() else None,
                   cross_step=cross_step(Mm), plateau={k: plateau(Mm, k) for k in ("chi_u1", "chih_u1", "flips", "sig_sigma_lin_cv")},
                   t_q_rms_V=dict(h=float(np.std(t_q["h"])), v=float(np.std(t_q["v"]))), steps_done=float(Mm["step"][-1]))
        dn = t32 / "phys_latch_24x8_s0"
        if (dn / "metrics.csv").exists():
            Mn = load(dn); rec["nominal_row_plateau"] = {k: plateau(Mn, k) for k in ("chi_u1", "chih_u1", "flips", "sig_sigma_lin_cv")}
        an["mismatch_24x8"] = rec
    with open(RES / "t32" / "analysis.json", "w") as f:
        json.dump(an, f, indent=1, default=float)
    print(json.dumps(an, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
