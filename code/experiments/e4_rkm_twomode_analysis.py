"""The reading of task clln-e4-rkm-twomode's rows (experiments/e4_rkm_twomode.py): per row the basis-free count's staircase and the onset steps, the
heat's accepted onsets (Part AF's segmentation and amendment-1 acceptance) matched to the count's changes, the second window from the first direction's
saturation (Part V rule v) with its two-segment fit (Part AH's kink clause: |z| >= 3 and the slope factor at least 3) and the online detector z3f3, the
shifted-onset prediction in the node-weighted form (Part X, Part AF rule i), the law's coefficients per kink against Part X's uniform-mode k_e and the
flips law, the bias readings of the trainable-bias route, and the basis-free directions' overlaps with the data's modes from the stored W snapshots
(the chain rerun at the snapshot). Commands: analyze (analysis.json, tables.md, readings/<id>.json), figures.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments import e4_rkm_twomode as TM
from experiments import e4_rkm_collapse as C
from experiments import e4_rkm_detector as DET
from experiments import e4_rkm_mnist_law as ML
from experiments import e4_rkm_mnist_law_2 as ML2
from experiments import e4_rkm_dissip_theory as DT
from experiments import e4_rkm_dissip_theory_reader as DTR
from clln_edges import rkm_noneq as Q

jdump, jload, utcnow = TM.jdump, TM.jload, TM.utcnow
HOLD = 3                 # a count change is held this many checkpoints (the declaration's acceptance)
SAT_FRAC = 0.9           # the first direction's saturation: its basis-free singular value at this fraction of its plateau before the second onset
MATCH_DEC = 0.3          # a heat onset within this many decades of a count change is matched to it
E_MIN = 0.2              # Part AL rule ii: the first-kink secant at the first checkpoint with e_tot at or above this
E_ON = TM.E_ON           # 0.02, the count threshold (Part AL)


def fnum(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load_row(rid):
    d = TM.ROOT / "runs" / rid
    cfg = jload(d / "config.json")
    rows = [r for r in csv.DictReader(open(d / "metrics.csv")) if r.get("cvh_sv1", "") not in ("", "nan")]
    cols = {}
    for k in rows[0]:
        cols[k] = np.array([fnum(r.get(k, "")) for r in rows])
    cols["step"] = cols["step"].astype(int)
    finished = (d / "log.txt").exists() and "done" in open(d / "log.txt").read()
    # a row stopped within 2 percent of its budget (mnist28s seed 1, stopped at 99000 of 100000 by a pid error, section 9) is read as complete to its last checkpoint
    done = finished or int(cols["step"][-1]) >= 0.98 * int(cfg["steps"])
    return dict(id=rid, dir=d, cfg=cfg, cols=cols, n=len(rows), done=done, finished=finished, stopped_early=bool(done and not finished), n_v=int(cfg["n_v"]), n_h=int(cfg["nh"]), seed=int(cfg["seed"]), arm=cfg["arm"], dataset=cfg["dataset"],
                mean_kept=bool(cfg.get("twomode", {}).get("mean_kept", True)), bias_clip=cfg.get("twomode", {}).get("bias_clip_S"), protocol=cfg.get("mnist_law_3", {}).get("protocol", cfg.get("tag", "")))


def count_onsets(cnt, hold=HOLD):
    """The step index at which the count first holds at or above k for `hold` checkpoints, for k = 1, 2, 3, 4."""
    out = {}
    n = cnt.size
    for k in (1, 2, 3, 4):
        idx = None
        for i in range(n - hold + 1):
            if np.all(cnt[i:i + hold] >= k):
                idx = i; break
        out[k] = idx
    return out


def saturation_index(sv1, i_on1, i_on2):
    """Part V rule v: the first direction's saturation, the first index at or after its onset where its basis-free singular value reaches SAT_FRAC of its
    plateau (its maximum between the first onset and the second onset, or the end)."""
    if i_on1 is None:
        return None
    hi = i_on2 if i_on2 is not None else sv1.size
    plateau = float(np.max(sv1[i_on1:hi])) if hi > i_on1 else float(sv1[i_on1])
    cand = np.where(sv1[i_on1:hi] >= SAT_FRAC * plateau)[0]
    return int(i_on1 + cand[0]) if cand.size else i_on1


def window_fit(x, y, lo, hi):
    """The two-segment fit on [lo, hi] (inclusive) with Part AH's clauses, and the online detector z3f3 on the same window."""
    if hi - lo + 1 < 9:
        return dict(status="too short", n=int(hi - lo + 1))
    f = DET.two_segment_fit(x[lo:hi + 1], y[lo:hi + 1], min_pts=4)
    if not f:
        return dict(status="no fit")
    fac = (f["slope_after"] / f["slope_before"]) if f["slope_before"] != 0 else float("inf")
    det, _ = DET.online_detect(x, y, lo, hi, sign=-1.0)
    out = dict(status="ok", n=int(hi - lo + 1), breakpoint=f["breakpoint"], z=f["z_change"], slope_before=f["slope_before"], slope_after=f["slope_after"], factor=float(fac),
               kink_clause=bool(np.isfinite(f["z_change"]) and abs(f["z_change"]) >= 3 and f["slope_after"] < f["slope_before"] and (fac >= 3 or f["slope_before"] >= 0)),
               z3_fired=det["z3"] is not None, z3f3_fired=det["z3f3"] is not None)
    for rule in ("z3", "z3f3"):
        if det[rule] is not None:
            out[f"{rule}_index"] = int(det[rule]["index"]); out[f"{rule}_breakpoint"] = float(det[rule]["breakpoint"])
    return out


def basis_free_overlaps(row, which=("init", "end"), n_chains=128, n_sweeps=300, long_sweeps=3000, n_long_chains=32):
    """The basis-free directions at the stored W snapshots (the chain rerun from data rows; a reading, not the row's stream): the singular vectors of the
    chains' cross-covariance and their overlaps with the data mean direction and the data's top covariance modes."""
    p = row["dir"] / "snaps.npz"
    if not p.exists():
        return {}
    z = np.load(p, allow_pickle=True); why = [str(w) for w in z["why"]]; steps = z["step"]
    D = C.get_data(row["dataset"]); S = D["spins"]; mean_dir = D["mean"] / max(np.linalg.norm(D["mean"]), 1e-30); cm = D["cov_modes"][:, :6]
    setting = row["cfg"]["setting"]; m = C.make_rkm(row["n_v"], row["n_h"], row["seed"], "cpu", setting)
    out = {}
    for i, (w, st) in enumerate(zip(why, steps)):
        if not (w in which or w.startswith("count_")) or (w.startswith("count_") and int(st) > 0 and sum(1 for x in why[:i] if x == w) > 0):
            continue
        m.W = torch.tensor(z[f"W_{i}"], dtype=m.dtype); m.a = torch.tensor(z[f"a_{i}"], dtype=m.dtype); m.b = torch.tensor(z[f"b_{i}"], dtype=m.dtype)
        ch = Q.chain_of(m)
        gen = torch.Generator().manual_seed(4321 + row["seed"])
        rng = np.random.default_rng(99 + row["seed"]); idx = rng.choice(S.shape[0], n_chains, replace=True)
        v0 = torch.tensor(S[idx], dtype=torch.float64)
        rec = Q.run_chain(ch, v0, n_sweeps, gen, chain_means_from=n_sweeps // 4)
        vc = rec.v_cmean.numpy(); hc = rec.h_cmean.numpy()
        sv, ev, n_cvh, n_cvv = ML2.basis_free_count(vc, hc, row["n_v"], row["n_h"])
        X = vc.T @ hc / (vc.shape[0] * math.sqrt(row["n_v"] * row["n_h"]))          # UNCENTERED, as the count (Part AL): the mean direction is a frozen direction
        U, s, Vt = np.linalg.svd(X, full_matrices=False)
        ent = dict(step=int(st), why=w, sv=[float(x) for x in sv[:4]], count=int(n_cvh), dirs=[])
        # the hop-resolved amplitude along the basis-free directions (Part AQ): a long chain with the per-sweep projections, the rms amplitude per spin,
        # the fraction of sweeps outside the band |m| < 0.15 (the critical band) and the sign changes outside it per chain per 1000 sweeps
        K3 = min(3, U.shape[1]); dirs_v = torch.tensor(U[:, :K3], dtype=torch.float64); dirs_h = torch.tensor(Vt[:K3].T, dtype=torch.float64)
        gen2 = torch.Generator().manual_seed(8765 + row["seed"]); n_long = long_sweeps
        rec2 = Q.run_chain(ch, v0[:n_long_chains], n_long, gen2, dirs_v=dirs_v, dirs_h=dirs_h)
        mv = rec2.mv[n_long // 10:] / math.sqrt(row["n_v"]); mh = rec2.mh[n_long // 10:] / math.sqrt(row["n_h"])   # (T, B, K3) amplitudes per spin
        for j in range(K3):
            u = U[:, j]; a = mv[:, :, j]; ah = mh[:, :, j]
            sgn = np.sign(a) * (np.abs(a) > 0.15); hops = 0; n_out = 0
            for b_ in range(a.shape[1]):
                sb = sgn[:, b_][sgn[:, b_] != 0]
                if sb.size:
                    hops += int((np.diff(sb) != 0).sum()); n_out += 1
            ent["dirs"].append(dict(k=j + 1, sv=float(sv[j]) if j < sv.size else None, vs_mean=float(abs(u @ mean_dir)), vs_cov=[float(abs(u @ cm[:, c])) for c in range(cm.shape[1])],
                                    ipr=TM.ipr(u), amp_rms_v=float(np.sqrt((a ** 2).mean())), amp_rms_h=float(np.sqrt((ah ** 2).mean())), amp_abs_mean_v=float(np.abs(a).mean()),
                                    frac_outside_band=float((np.abs(a) > 0.15).mean()), hops_per_chain_per_1000=float(hops / max(a.shape[1], 1) / (a.shape[0] / 1000.0)),
                                    chi_full_v=float(a.var() * row["n_v"]), long_sweeps=int(n_long)))
        out[f"{w}_{int(st)}"] = ent
    return out


def read_row(rid, overlaps=True):
    row = load_row(rid); c = row["cols"]; n = row["n"]; nv, nh = row["n_v"], row["n_h"]
    st = c["step"]; x = np.log10(st + 10.0)
    y = c["sig_sigma_lin_cv"] / c["sig_sigma_lin_cv"][0]; yu = c["unif_lin_cv"] / c["unif_lin_cv"][0] if "unif_lin_cv" in c and np.isfinite(c["unif_lin_cv"][0]) else None
    F = c["flips_per_sweep"] / c["flips_per_sweep"][0]
    cnt = c["n_modes_cvh"].astype(int); sv = [c[f"cvh_sv{j}"] for j in range(1, 5)]
    on = count_onsets(cnt)
    out = dict(id=rid, done=row["done"], finished=row["finished"], stopped_early=row["stopped_early"], n_checkpoints=int(n), last_step=int(st[-1]), n_v=nv, n_h=nh, seed=row["seed"], arm=row["arm"], dataset=row["dataset"], protocol=row["protocol"],
               mean_kept=row["mean_kept"], bias_clip_S=row["bias_clip"], count_max=int(cnt.max()), count_end=int(cnt[-1]),
               onset_steps={k: (int(st[i]) if i is not None else None) for k, i in on.items()}, onset_index={k: i for k, i in on.items()},
               cvh_sv_end=[float(s[-1]) for s in sv], cvh_sv_max=[float(s.max()) for s in sv], e_tot_end=float(c["e_tot"][-1]), q_v_end=float(c["q_v"][-1]), q_h_end=float(c["q_h"][-1]),
               f_exact_end=float(c["f_exact"][-1]), heat_end=float(y[-1]), flips_end=float(F[-1]), unif_heat_end=(float(yu[-1]) if yu is not None else None),
               weff_end=[float(c[f"weff_p{j}"][-1]) for j in range(1, 5)], chi_end=[float(c[f"chi_p{j}"][-1]) for j in range(1, 5)])
    # the rms-based ordered energy along W's top four pairs (the hopping chains' time means under-read a weakly ordered direction, Part AQ): the excess of the
    # full per-pair variance over its init on each layer, e_rms,k = sqrt(max(chi_k - chi_k(0), 0) max(chih_k - chih_k(0), 0) / (N_v N_h)), summed; and the
    # rms-based frozen fraction f_rms = (N_v sum_k dchi_k / N_v + N_h sum_k dchih_k / N_h) / (N_v + N_h)
    dchi = [np.maximum(c[f"chi_p{j}"] - c[f"chi_p{j}"][0], 0.0) for j in range(1, 5)]; dchih = [np.maximum(c[f"chih_p{j}"] - c[f"chih_p{j}"][0], 0.0) for j in range(1, 5)]
    e_rms = sum(np.sqrt(a * b) for a, b in zip(dchi, dchih)) / math.sqrt(nv * nh)
    f_rms = (sum(dchi) + sum(dchih)) / (nv + nh)
    out["e_rms_end"] = float(e_rms[-1]); out["f_rms_end"] = float(f_rms[-1]); out["e_rms_pairs_end"] = [float(np.sqrt(a[-1] * b[-1]) / math.sqrt(nv * nh)) for a, b in zip(dchi, dchih)]
    out["k_f_rms_end"] = float((1 - F[-1]) / f_rms[-1]) if f_rms[-1] > 0.01 else None
    i_r = np.where(e_rms >= E_MIN)[0]
    out["k_e_rms_secant_first_e02"] = dict(step=int(st[i_r[0]]), e_rms=float(e_rms[i_r[0]]), heat=float(y[i_r[0]]), k_e=float((1 - y[i_r[0]]) / e_rms[i_r[0]]),
                                          k_e_unif=(float((1 - yu[i_r[0]]) / e_rms[i_r[0]]) if yu is not None else None)) if i_r.size else None
    sel_r = e_rms > 0.02
    if sel_r.sum() > 5:
        A = np.vstack([e_rms[sel_r], np.ones(sel_r.sum())]).T
        out["k_e_rms_whole_ols"] = float(-np.linalg.lstsq(A, y[sel_r], rcond=None)[0][0])
        if yu is not None:
            out["k_e_rms_whole_ols_unif"] = float(-np.linalg.lstsq(A, yu[sel_r], rcond=None)[0][0])
    # the flips law and the first-kink secant (Part AL rule ii), the whole-row OLS
    f = c["f_exact"]; e = c["e_tot"]
    out["k_f_end"] = float((1 - F[-1]) / f[-1]) if f[-1] > 0.01 else None
    i_e = np.where(e >= E_MIN)[0]
    out["k_e_secant_first_e02"] = dict(step=int(st[i_e[0]]), e_tot=float(e[i_e[0]]), heat=float(y[i_e[0]]), k_e=float((1 - y[i_e[0]]) / e[i_e[0]])) if i_e.size else None
    sel = e > 0.02
    if sel.sum() > 5:
        A = np.vstack([e[sel], np.ones(sel.sum())]).T; cfit = np.linalg.lstsq(A, y[sel], rcond=None)[0]; out["k_e_whole_ols"] = float(-cfit[0])
    s4 = (nv / nh) ** 0.25; out["k_e_partX_uniform"] = float(DT.ALPHA * (s4 + 1 / s4)); out["k_e_partX_saturation"] = float(2 * DT.ALPHA)
    # the heat's accepted onsets over the whole row (Part AF) matched to the count's changes
    br = ML.segment_breaks(x, y); acc = ML.accept_onsets(br)
    out["heat_breaks_n"] = len(br); out["heat_onsets"] = [dict(step=float(10 ** b["x"] - 10), x=b["x"], z=b["z"], slope_before=b["slope_before"], slope_after=b["slope_after"]) for b in acc]
    matched = {}
    for k, i in on.items():
        if i is None:
            continue
        xk = x[i]; best = None
        for b in acc:
            d = abs(b["x"] - xk)
            if d <= MATCH_DEC and (best is None or d < best["dist"]):
                best = dict(dist=float(d), heat_onset_step=float(10 ** b["x"] - 10), z=b["z"], slope_before=b["slope_before"], slope_after=b["slope_after"])
        matched[k] = best
    out["heat_onset_matched_to_count"] = matched
    if yu is not None:
        bru = ML.segment_breaks(x, yu); accu = ML.accept_onsets(bru)
        out["unif_heat_onsets"] = [dict(step=float(10 ** b["x"] - 10), z=b["z"]) for b in accu]
    # the second window: from the first direction's saturation to the third onset or the end
    i1, i2, i3 = on[1], on[2], on[3]
    i_sat = saturation_index(sv[0], i1, i2)
    out["saturation_index"] = i_sat; out["saturation_step"] = int(st[i_sat]) if i_sat is not None else None
    if i_sat is not None:
        hi = (i3 if i3 is not None else n - 1)
        w = window_fit(x, y, i_sat, hi); w["window_steps"] = [int(st[i_sat]), int(st[hi])]
        if i2 is not None and w.get("status") == "ok":
            w["kink_minus_onset2_decades"] = float(w["breakpoint"] - x[i2]); w["kink_step"] = float(10 ** w["breakpoint"] - 10)
            w["onset2_inside_window"] = bool(i_sat <= i2 <= hi)
            # the energy increment of the second direction inside the window
            w["e_tot_at_sat"] = float(e[i_sat]); w["e_tot_end"] = float(e[hi]); w["heat_at_sat"] = float(y[i_sat]); w["heat_end"] = float(y[hi])
            de = e[hi] - e[i_sat]; w["k_e_incremental"] = float(-(y[hi] - y[i_sat]) / de) if abs(de) > 0.01 else None
            der = e_rms[hi] - e_rms[i_sat]; w["k_e_rms_incremental"] = float(-(y[hi] - y[i_sat]) / der) if abs(der) > 0.01 else None
            w["k_e_rms_incremental_unif"] = float(-(yu[hi] - yu[i_sat]) / der) if (yu is not None and abs(der) > 0.01) else None
            w["e_rms_at_sat"] = float(e_rms[i_sat]); w["e_rms_end"] = float(e_rms[hi])
            w["sv2_at_window_end"] = float(sv[1][hi])
        # the step reading (this scout): the heat falls in STEPS at the onsets (each fall then a plateau), so a two-segment fit over a window that holds a
        # fall and the plateau after it puts its breakpoint at the fall's END; the kink at the onset is read by the two-segment fit from the saturation to
        # the steepest point of the next fall (plus two points): its breakpoint is the fall's start
        # the window's end for the step reading: the EARLIEST onset of the third direction by any criterion (the count's threshold comes after the third
        # direction's gain crossing and chi rise, whose fall would otherwise be the steepest point)
        g3 = c["weff_p3"] ** 2 * c["rhov_p3"] * c["rhoh_p3"]; cr3 = np.where(g3 >= 1.0)[0]; ch3 = np.where(c["chi_p3"] >= 2.0 * c["chi_p3"][0])[0]
        cands = [k for k in (i3, (int(cr3[0]) if cr3.size else None), (int(ch3[0]) if ch3.size else None)) if k is not None and k > i_sat + 4]
        hi3 = min(cands) if cands else hi
        sl = np.gradient(y, x); j_st = int(i_sat + 1 + np.argmin(sl[i_sat + 1:hi3 + 1])) if hi3 > i_sat + 1 else hi3
        hi2 = min(hi3, j_st + 2)
        ws = window_fit(x, y, i_sat, hi2); ws["window_steps"] = [int(st[i_sat]), int(st[hi2])]; ws["steepest_step"] = int(st[j_st]); ws["steepest_slope_per_decade"] = float(sl[j_st]); ws["third_onset_step_earliest"] = int(st[hi3])
        if ws.get("status") == "ok":
            ws["kink_step"] = float(10 ** ws["breakpoint"] - 10)
            if i2 is not None:
                ws["kink_minus_onset2_decades"] = float(ws["breakpoint"] - x[i2])
            g2 = c["weff_p2"] ** 2 * c["rhov_p2"] * c["rhoh_p2"]; cr = np.where(g2 >= 1.0)[0]
            ws["kink_minus_gain2_decades"] = float(ws["breakpoint"] - x[cr[0]]) if cr.size else None
        out["second_step"] = ws
        if yu is not None:
            wsu = window_fit(x, yu, i_sat, hi2); out["second_step_unif"] = wsu
        out["second_window"] = w
        if yu is not None:
            out["second_window_unif"] = window_fit(x, yu, i_sat, hi)
        # the same fit against the second W-pair's effective coupling (secondary)
        w2 = c["weff_p2"]
        if np.all(np.isfinite(w2[i_sat:hi + 1])) and w2[hi] > w2[i_sat]:
            out["second_window_vs_weff2"] = window_fit(w2, y, i_sat, hi)
    # the shifted onset (Part X in the node-weighted form): the W pairs' ordered-background gains g_k = weff_k^2 rhov_k rhoh_k at the count's changes
    gains = {}
    for j in range(1, 5):
        g = c[f"weff_p{j}"] ** 2 * c[f"rhov_p{j}"] * c[f"rhoh_p{j}"]
        gains[f"p{j}"] = dict(end=float(g[-1]), max=float(np.nanmax(g)), at_onset2=(float(g[i2]) if i2 is not None else None), at_onset1=(float(g[i1]) if i1 is not None else None),
                              cross1_step=(int(st[np.where(g >= 1.0)[0][0]]) if np.any(g >= 1.0) else None), weff_at_onset2=(float(c[f"weff_p{j}"][i2]) if i2 is not None else None))
    out["pair_gains_node_weighted"] = gains
    if i1 is not None:
        m1v = float(c["mv_p1"][min(i1 + 5, n - 1)]); m1h = float(c["mh_p1"][min(i1 + 5, n - 1)])
        w2on, rv, rh = DTR.second_onset_pred(m1v, m1h)
        out["shifted_onset_uniform"] = dict(m1v=m1v, m1h=m1h, w2_onset=float(w2on), rho_v=float(rv), rho_h=float(rh))
    # the direction table (this scout's reading): for W's top four pairs, the onset by the time-mean energy (|e_k| > E_ON held 3), by the rms energy
    # (e_rms,k > E_ON held 3), by the node-weighted gain crossing 1, by the full chi crossing twice its init; the nearest accepted heat onset to each
    # with its distance in decades (the kink is read at the direction's ONSET: its gain crossing and its chi rise, which precede the time-mean count)
    def held(cond, hold=HOLD):
        for i in range(cond.size - hold + 1):
            if np.all(cond[i:i + hold]):
                return int(i)
        return None
    dirs = []
    for j in range(1, 5):
        ek = np.abs(c[f"e_p{j}"]); erk = np.sqrt(dchi[j - 1] * dchih[j - 1]) / math.sqrt(nv * nh); g = c[f"weff_p{j}"] ** 2 * c[f"rhov_p{j}"] * c[f"rhoh_p{j}"]; chik = c[f"chi_p{j}"]
        rec = dict(pair=j, onset_timemean=held(ek > E_ON), onset_rms=held(erk > E_ON), onset_gain=held(g >= 1.0), onset_chi2x=held(chik >= 2.0 * chik[0]), e_rms_end=float(erk[-1]), e_end=float(ek[-1]))
        for key in ("onset_timemean", "onset_rms", "onset_gain", "onset_chi2x"):
            i = rec[key]; rec[key + "_step"] = int(st[i]) if i is not None else None
            if i is not None and acc:
                d = [abs(b["x"] - x[i]) for b in acc]; jb = int(np.argmin(d))
                rec[key + "_nearest_heat_onset_step"] = float(10 ** acc[jb]["x"] - 10); rec[key + "_dist_dec"] = float(d[jb]); rec[key + "_matched"] = bool(d[jb] <= MATCH_DEC)
        dirs.append(rec)
    out["direction_table"] = dirs
    out["count_rms_end"] = int(sum(1 for d in dirs if d["e_rms_end"] > E_ON)); out["count_rms_max"] = int(max(sum(1 for j in range(4) if np.sqrt(dchi[j][i] * dchih[j][i]) / math.sqrt(nv * nh) > E_ON) for i in range(n)))
    # the bias route's readings
    if row["mean_kept"]:
        keys = ("a_absmax_S", "a_frac_at_clip", "a_rms_S", "a_shift_over_need", "a_shift_rms_sigma_t", "b_absmax_S", "b_frac_at_clip", "q_mean_dir", "chain_mean_vs_data_mean_cos", "chain_mean_residual_rms")
        out["bias"] = {k: dict(end=float(c[k][-1]), at_onset1=(float(c[k][i1]) if i1 is not None else None), at_5000=float(c[k][np.searchsorted(st, 5000)]) if st[-1] >= 5000 else None) for k in keys if k in c}
        out["bias"]["q_h_at_onset1_plus5"] = float(c["q_h"][min(i1 + 5, n - 1)]) if i1 is not None else None
    if overlaps:
        try:
            out["basis_free_dirs"] = basis_free_overlaps(row)
        except Exception as ex:                      # noqa: BLE001
            out["basis_free_dirs_error"] = repr(ex)
    return out


def cmd_analyze(a):
    ids = sorted(p.parent.name for p in (TM.ROOT / "runs").glob("*/metrics.csv") if "bench" not in p.parent.name)
    (TM.ROOT / "readings").mkdir(exist_ok=True)
    rows = []
    for rid in ids:
        try:
            r = read_row(rid)
        except Exception as ex:                      # noqa: BLE001
            print(rid, "failed", repr(ex)); continue
        jdump(r, TM.ROOT / "readings" / f"{rid}.json"); rows.append(r)
        w = r.get("second_window", {}) or {}
        print(f"{rid}: done {r['done']} steps {r['last_step']} count max {r['count_max']} onsets {r['onset_steps']} heat_end {r['heat_end']:.3f} flips_end {r['flips_end']:.3f} "
              f"e_tot {r['e_tot_end']:.3f} k_e1 {(r['k_e_secant_first_e02'] or {}).get('k_e', float('nan')):.2f} second window {w.get('status')} z {w.get('z', float('nan')):.1f} factor {w.get('factor', float('nan')):.2f} "
              f"kink-onset2 {w.get('kink_minus_onset2_decades', float('nan')):.2f} dec; heat onsets matched {[k for k, v in r['heat_onset_matched_to_count'].items() if v]}")
    an = dict(generated=utcnow(), rows=rows, clauses=clauses(rows))
    jdump(an, TM.ROOT / "analysis.json")
    (TM.ROOT / "tables.md").write_text(tables(rows, an["clauses"]))
    print(json.dumps(an["clauses"], indent=1, default=float)[:3000])


def clauses(rows):
    done = [r for r in rows if r["done"]]
    sc = [r for r in done if not r["mean_kept"]]; bias = [r for r in done if r["mean_kept"]]
    def frac(lst, cond):
        return (sum(1 for r in lst if cond(r)), len(lst))
    out = {}
    out["P2a_fashion14s_count2"] = frac([r for r in sc if r["dataset"] == "fashion14s"], lambda r: r["count_max"] >= 2)
    out["P2a_fashion14s_count3"] = frac([r for r in sc if r["dataset"] == "fashion14s"], lambda r: r["count_max"] >= 3)
    out["P2b_mnist28s_count2"] = frac([r for r in sc if r["dataset"].startswith("mnist28s")], lambda r: r["count_max"] >= 2)
    out["P1b_bias_rows_count2"] = frac(bias, lambda r: r["count_max"] >= 2)
    out["P1b_bias_rows_count3"] = frac(bias, lambda r: r["count_max"] >= 3)
    out["P1a_bias_absorbs_mean_(a_shift_over_need_end_over_0.3)"] = frac(bias, lambda r: (r.get("bias", {}).get("a_shift_over_need", {}) or {}).get("end", 0) > 0.3)
    ordering = [r for r in done if r["count_max"] >= 1]
    out["P3a_first_onset_matched"] = frac(ordering, lambda r: r["heat_onset_matched_to_count"].get(1) is not None)
    out["P3a_k_e1_in_band"] = frac([r for r in ordering if r["k_e_secant_first_e02"]], lambda r: 1.2 <= r["k_e_secant_first_e02"]["k_e"] <= 2.1)
    two = [r for r in done if r["count_max"] >= 2]
    out["P3b_second_onset_matched_heat_onset"] = frac(two, lambda r: r["heat_onset_matched_to_count"].get(2) is not None)
    out["P3b_second_window_kink_clause"] = frac(two, lambda r: (r.get("second_window") or {}).get("kink_clause", False))
    out["P3b_z3f3_fired_in_window"] = frac(two, lambda r: (r.get("second_window") or {}).get("z3f3_fired", False))
    out["P3b_kink_within_0.3dec_of_onset2"] = frac(two, lambda r: abs((r.get("second_window") or {}).get("kink_minus_onset2_decades", 9)) <= 0.3)
    out["P3c_incremental_within_1.5x_of_first"] = frac([r for r in two if (r.get("second_window") or {}).get("k_e_incremental") and r["k_e_secant_first_e02"]],
                                                       lambda r: 1 / 1.5 <= r["second_window"]["k_e_incremental"] / r["k_e_secant_first_e02"]["k_e"] <= 1.5)
    return out


def tables(rows, cl):
    L = ["# Tables (task clln-e4-rkm-twomode)", "", f"generated {utcnow()}", "", "## Rows", "",
         "| row | done | steps | count max (onsets 1 / 2 / 3) | cvh sv end (1, 2, 3) | heat end | flips end | e_tot end | k_e secant (first e >= 0.2) | k_e whole OLS | k_f | heat onsets matched to count 1 / 2 / 3 | second window: z, factor, kink - onset2 (dec), z3f3 | k_e incremental | bias a_absmax, frac at clip, shift/need, q_mean, q_h |", "|" + "---|" * 15]
    for r in rows:
        w = r.get("second_window") or {}; m = r["heat_onset_matched_to_count"]; b = r.get("bias") or {}
        ke1 = r["k_e_secant_first_e02"]["k_e"] if r["k_e_secant_first_e02"] else float("nan")
        L.append(f"| {r['id']} | {r['done']} | {r['last_step']} | {r['count_max']} ({r['onset_steps'][1]} / {r['onset_steps'][2]} / {r['onset_steps'][3]}) | {', '.join(f'{v:.3f}' for v in r['cvh_sv_end'][:3])} | {r['heat_end']:.3f} | {r['flips_end']:.3f} | {r['e_tot_end']:.3f} | {ke1:.2f} | {r.get('k_e_whole_ols', float('nan')):.2f} | {r['k_f_end'] if r['k_f_end'] is None else round(r['k_f_end'], 2)} | "
                 f"{'/'.join('yes' if m.get(k) else 'no' for k in (1, 2, 3))} | {w.get('z', float('nan')):.1f}, {w.get('factor', float('nan')):.2f}, {w.get('kink_minus_onset2_decades', float('nan')):.2f}, {w.get('z3f3_fired')} | {w.get('k_e_incremental')} | "
                 f"{b.get('a_absmax_S', {}).get('end', float('nan')):.3f}, {b.get('a_frac_at_clip', {}).get('end', float('nan')):.2f}, {b.get('a_shift_over_need', {}).get('end', float('nan')):.2f}, {b.get('q_mean_dir', {}).get('end', float('nan')):.2f}, {r['q_h_end']:.2f} |")
    L += ["", "## The directions: onsets by four criteria and the nearest accepted heat onset (steps; dist in decades)", "",
          "| row | pair | onset by the time-mean energy | by the rms energy | by the node-weighted gain crossing 1 | by chi at 2x its init | nearest heat onset to the gain crossing (dist) | e_rms at the end |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        for d in r.get("direction_table", []):
            L.append(f"| {r['id']} | {d['pair']} | {d['onset_timemean_step']} | {d['onset_rms_step']} | {d['onset_gain_step']} | {d['onset_chi2x_step']} | {d.get('onset_gain_nearest_heat_onset_step')} ({d.get('onset_gain_dist_dec', float('nan')):.2f}) | {d['e_rms_end']:.3f} |")
    L += ["", "## The second step (the two-segment fit from the first direction's saturation to the steepest point of the next fall)", "",
          "| row | window (steps) | kink start (step) | from the count's onset 2 (dec) | from pair 2's gain crossing (dec) | z | slope factor | kink clause | z3f3 fired | companion: z, factor |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        w = r.get("second_step") or {}; wu = r.get("second_step_unif") or {}
        if w.get("status") == "ok":
            L.append(f"| {r['id']} | {w['window_steps']} | {w.get('kink_step', float('nan')):.0f} | {w.get('kink_minus_onset2_decades', float('nan')):.3f} | {w.get('kink_minus_gain2_decades') if w.get('kink_minus_gain2_decades') is None else round(w['kink_minus_gain2_decades'], 3)} | {w['z']:.1f} | {w['factor']:.2f} | {w['kink_clause']} | {w['z3f3_fired']} | {wu.get('z', float('nan')):.1f}, {wu.get('factor', float('nan')):.2f} |")
    L += ["", "## The rms readings (the hopping directions' amplitude; Part AQ)", "",
          "| row | count by the time means (max, end) | count by the rms energy (max, end) | e_rms end (pairs 1 to 4) | f_rms end | k_f on f_exact | k_f on f_rms | k_e secant on e_rms | k_e OLS on e_rms (circuit, companion) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        ks = r.get("k_e_rms_secant_first_e02") or {}
        L.append(f"| {r['id']} | {r['count_max']}, {r['count_end']} | {r['count_rms_max']}, {r['count_rms_end']} | {', '.join(f'{v:.3f}' for v in r['e_rms_pairs_end'])} | {r['f_rms_end']:.3f} | {r['k_f_end'] if r['k_f_end'] is None else round(r['k_f_end'], 2)} | {r['k_f_rms_end'] if r['k_f_rms_end'] is None else round(r['k_f_rms_end'], 2)} | {ks.get('k_e') if not ks else round(ks['k_e'], 2)} | {r.get('k_e_rms_whole_ols')}, {r.get('k_e_rms_whole_ols_unif')} |")
    L += ["", "## Clauses (met, of)", ""] + [f"- {k}: {v[0]} of {v[1]}" for k, v in cl.items()]
    L += ["", "## Basis-free directions at the snapshots (overlaps with the data mean and the covariance modes 1 to 6)", ""]
    for r in rows:
        for w, ent in (r.get("basis_free_dirs") or {}).items():
            for d in ent["dirs"]:
                L.append(f"- {r['id']} {w} (step {ent['step']}, count {ent['count']}): direction {d['k']} sv {d['sv']}: vs mean {d['vs_mean']:.2f}, vs cov {[round(v, 2) for v in d['vs_cov']]}, ipr {d['ipr']:.1f}")
    return "\n".join(L) + "\n"


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (TM.ROOT / "figures").mkdir(exist_ok=True)
    ids = sorted(p.parent.name for p in (TM.ROOT / "runs").glob("*/metrics.csv") if "bench" not in p.parent.name)
    groups = {}
    for rid in ids:
        row = load_row(rid); groups.setdefault((row["dataset"], row["n_h"], row["mean_kept"]), []).append(row)
    for (ds, nh, mk), rows in groups.items():
        fig, ax = plt.subplots(3, 1, figsize=(9, 10), sharex=True)
        for row in rows:
            c = row["cols"]; st = c["step"] + 10; lab = f"{row['arm']} s{row['seed']}"
            for j, ls in zip(range(1, 4), ("-", "--", ":")):
                ax[0].plot(st, c[f"cvh_sv{j}"], ls, label=f"{lab} sv{j}" if j == 1 else None)
            ax[1].plot(st, c["sig_sigma_lin_cv"] / c["sig_sigma_lin_cv"][0], "-", label=f"{lab} circuit")
            if "unif_lin_cv" in c and np.isfinite(c["unif_lin_cv"][0]):
                ax[1].plot(st, c["unif_lin_cv"] / c["unif_lin_cv"][0], ":", label=f"{lab} uniform-gain companion")
            ax[2].plot(st, c["flips_per_sweep"] / c["flips_per_sweep"][0], "-", label=lab)
            ax[2].plot(st, c["e_tot"], "--", label=f"{lab} e_tot")
            rd = TM.ROOT / "readings" / f"{row['id']}.json"
            if rd.exists():
                r = jload(rd)
                for k, s in r["onset_steps"].items():
                    if s is not None:
                        for axx in ax:
                            axx.axvline(s + 10, color="k", alpha=0.25, lw=0.8)
        ax[0].set_ylabel("basis-free singular values 1, 2, 3"); ax[0].axhline(TM.E_ON, color="r", lw=0.6); ax[0].set_xscale("log"); ax[0].legend(fontsize=7)
        ax[1].set_ylabel("heat sigma_lin / sigma_lin(0)"); ax[1].legend(fontsize=7)
        ax[2].set_ylabel("flips / flips(0) and e_tot"); ax[2].set_xlabel("update + 10"); ax[2].legend(fontsize=7)
        ax[0].set_title(f"{ds} N_h {nh} ({'mean kept, trainable biases' if mk else 'spin-centered'}); vertical lines: the basis-free count's onsets")
        fig.tight_layout(); fig.savefig(TM.ROOT / "figures" / f"{ds}_h{nh}_{'bias' if mk else 'sc'}.png", dpi=110); plt.close(fig)
        print("figure", ds, nh, mk)
