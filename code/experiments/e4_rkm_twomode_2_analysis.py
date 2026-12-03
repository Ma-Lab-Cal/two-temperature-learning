"""The reading of task clln-e4-rkm-twomode-2's rows (experiments/e4_rkm_twomode_2.py): Part AZ's readings per row (its analysis module on this root) plus,
per row, the three counts side by side (the basis-free time-mean count, the hop-resolved count on the data directions, the well count, the hop count on
W's pairs, the rms count) with their onsets and the time-mean count's flicker; the per-direction step reader (every direction with a gain crossing: the
two-segment fit from the previous direction's saturation to the steepest point of the next fall, Part AH's kink clause, the online detector's z3 and
z3f3 firing with its latency in decades and in checkpoints after the crossing, the same on every other checkpoint, the plateau's scatter); the spacing of
consecutive crossings in updates and decades; the plateau-to-plateau coefficient of every step on the time-mean and the rms ordered energies against
Part X's uniform-mode k_e and its measured-variance form (Part X rule i); Part AZ's 0.1x rows read by the same step reader; Part 3's per-node table.
Commands: analyze (analysis.json, tables.md, readings/<id>.json, readings_landed/<id>.json), figures.
"""
from __future__ import annotations

import json
import math

import numpy as np

from experiments import e4_rkm_twomode_2 as TM2
from experiments import e4_rkm_twomode as TM
from experiments import e4_rkm_twomode_analysis as AN
from experiments import e4_rkm_detector as DET
from experiments import e4_rkm_dissip_theory as DT

jdump, jload, utcnow = TM2.jdump, TM2.jload, TM2.utcnow
HOLD = AN.HOLD
E_ON = TM2.E_ON
DD_NAMES = ["mean", "cov1", "cov2", "cov3", "cov4", "cov5"]
LANDED_IDS = [f"fashion14_paper_b20_nh784_s{s}_bias" for s in (0, 1, 2)]


def held(cond, hold=HOLD):
    cond = np.asarray(cond, bool)
    for i in range(cond.size - hold + 1):
        if np.all(cond[i:i + hold]):
            return int(i)
    return None


def count_onsets(cnt, kmax=6, hold=HOLD):
    out = {}
    for k in range(1, kmax + 1):
        out[k] = held(cnt >= k, hold)
    return out


def flicker(cnt, i_on, k):
    """After the count first holds at k (index i_on): the number of checkpoints at which it reads under k, and the number of downward changes."""
    if i_on is None:
        return dict(n_below=None, n_down=None)
    seg = cnt[i_on:]
    return dict(n_below=int((seg < k).sum()), n_down=int(((np.diff(seg) < 0) & (seg[1:] < k)).sum()))


def directions(c, basis, n_v, n_h):
    """Per direction: its node-weighted gain series, its amplitude series (e_hop on the data directions; the rms energy on W's pairs, with the hop
    product beside when recorded), its chi series and its name."""
    out = []
    if basis == "dd":
        for j in range(TM2.N_DATA_DIRS):
            if f"dd{j}_gain" not in c:
                return out
            out.append(dict(name=DD_NAMES[j], j=j, gain=c[f"dd{j}_gain"], amp=c[f"dd{j}_e_hop"], amp_tm=c[f"dd{j}_e_hop"], chi=c[f"dd{j}_chi_v"], hops=c.get(f"dd{j}_hops_v"), occ=c.get(f"dd{j}_occ_v"), out=c.get(f"dd{j}_out_v")))
    else:
        for j in range(1, 5):
            g = c[f"weff_p{j}"] ** 2 * c[f"rhov_p{j}"] * c[f"rhoh_p{j}"]
            dchi = np.maximum(c[f"chi_p{j}"] - c[f"chi_p{j}"][0], 0.0); dchih = np.maximum(c[f"chih_p{j}"] - c[f"chih_p{j}"][0], 0.0)
            out.append(dict(name=f"p{j}", j=j, gain=g, amp=(c[f"hop_p{j}"] if f"hop_p{j}" in c else np.sqrt(dchi * dchih) / math.sqrt(n_v * n_h)), amp_rms=np.sqrt(dchi * dchih) / math.sqrt(n_v * n_h), amp_tm=np.abs(c[f"e_p{j}"]), chi=c[f"chi_p{j}"], hop=c.get(f"hop_p{j}")))
    return out


def fit_window(xw, yw):
    """The two-segment fit on a window (arrays), Part AH's kink clause, the online detector's rules on the same window; the breakpoints in x."""
    ok = np.isfinite(yw); xw = xw[ok]; yw = yw[ok]
    if xw.size < 9:
        return dict(status="too short", n=int(xw.size))
    f = DET.two_segment_fit(xw, yw, min_pts=4)
    if not f:
        return dict(status="no fit", n=int(xw.size))
    fac = (f["slope_after"] / f["slope_before"]) if f["slope_before"] != 0 else float("inf")
    det, _ = DET.online_detect(xw, yw, 0, xw.size - 1, sign=-1.0)
    out = dict(status="ok", n=int(xw.size), breakpoint=float(f["breakpoint"]), z=float(f["z_change"]), slope_before=float(f["slope_before"]), slope_after=float(f["slope_after"]), factor=float(fac),
               kink_clause=bool(np.isfinite(f["z_change"]) and abs(f["z_change"]) >= 3 and f["slope_after"] < f["slope_before"] and (fac >= 3 or f["slope_before"] >= 0)))
    for rule in ("z3", "z3f3"):
        d = det[rule]
        out[f"{rule}_fired"] = d is not None
        if d is not None:
            out[f"{rule}_x"] = float(xw[int(d["index"])]); out[f"{rule}_breakpoint"] = float(d["breakpoint"]); out[f"{rule}_index_in_window"] = int(d["index"])
    return out


def step_reader(x, y, st, dirs, e_tot, e_rms, yu=None, sub=1):
    """Every direction with a gain crossing, in crossing order: the window from the previous direction's saturation (its amplitude at 0.9 of its plateau
    before this crossing; the first from index 0) to the steepest point of the heat's fall before the next crossing plus two; the fit and the detector
    on it (with `sub` 2 on every other checkpoint); the kink and the detections against the crossing in decades and in checkpoints; the plateau's rms
    scatter about a line over the window's part before the crossing; the plateau-to-plateau coefficients between consecutive windows' starts."""
    n = x.size
    # a direction's onset: its node-weighted gain crossing when it holds at 1, else its amplitude onset (a direction that drops both layers' slopes at
    # once, the mean direction at ratio 1/4, has no crossing: Part AZ at (196, 49)); the kind is recorded
    cr = []
    for d in dirs:
        i = held(d["gain"] >= 1.0); kind = "gain"
        if i is None:
            i = held(d["amp"] > E_ON); kind = "amp"
        if i is not None:
            cr.append((i, d, kind))
    cr = sorted(cr, key=lambda t: t[0])
    steps = []
    starts = []
    for k, (i_c, d, kind) in enumerate(cr):
        if k == 0:
            lo = 0
        else:
            # the previous direction's saturation by its TIME-MEAN amplitude (Part AZ's reader: the basis-free sv1 at 0.9 of its plateau), which comes
            # after the hop amplitude's (hopping chains carry the per-sweep amplitude before the wells settle, and the heat's fall ends with the wells)
            i_p, dp = cr[k - 1][0], cr[k - 1][1]
            plateau = float(np.max(dp["amp_tm"][i_p:i_c])) if i_c > i_p else float(dp["amp_tm"][i_p])
            cand = np.where(dp["amp_tm"][i_p:i_c] >= 0.9 * plateau)[0]
            lo = int(i_p + cand[0]) if cand.size else i_p
        i_next = cr[k + 1][0] if k + 1 < len(cr) else n - 1
        ch2 = np.where(cr[k + 1][1]["chi"] >= 2.0 * cr[k + 1][1]["chi"][0])[0] if k + 1 < len(cr) else np.array([])
        cands = [v for v in (i_next, (int(ch2[0]) if ch2.size else None)) if v is not None and v > i_c + 2]
        end_limit = min(cands) if cands else (i_next if i_next > i_c + 2 else n - 1)
        sl = np.gradient(y, x)
        j_st = int(lo + 1 + np.argmin(sl[lo + 1:end_limit + 1])) if end_limit > lo + 1 else end_limit
        hi = min(end_limit, max(j_st + 2, i_c + 4))          # at least four points past the onset (a held-3 gain crossing can lag a fall that started at the rounding)
        rec = dict(order=k + 1, name=d["name"], onset_kind=kind, cross_index=int(i_c), cross_step=int(st[i_c]), window=[int(st[lo]), int(st[hi])], window_index=[int(lo), int(hi)], steepest_step=int(st[j_st]), steepest_slope=float(sl[j_st]),
                   n_before_cross=int(max(i_c - lo, 0)), spacing_dec_from_previous=(float(x[i_c] - x[cr[k - 1][0]]) if k > 0 else None), spacing_updates_from_previous=(int(st[i_c] - st[cr[k - 1][0]]) if k > 0 else None),
                   step_size=float(y[lo] - y[hi]))
        for tag, s in (("fit", 1), ("fit_sub2", 2)):
            if tag == "fit_sub2" and sub != 1:
                continue
            f = fit_window(x[lo:hi + 1:s], y[lo:hi + 1:s])
            if f.get("status") == "ok":
                f["kink_minus_cross_dec"] = float(f["breakpoint"] - x[i_c]); f["kink_step"] = float(10 ** f["breakpoint"] - 10)
                for rule in ("z3", "z3f3"):
                    if f.get(f"{rule}_fired"):
                        f[f"{rule}_latency_dec"] = float(f[f"{rule}_x"] - x[i_c]); f[f"{rule}_latency_checkpoints"] = int(round((f[f"{rule}_x"] - x[i_c]) / max(np.mean(np.diff(x[lo:hi + 1])), 1e-9)))
                        f[f"{rule}_breakpoint_minus_cross_dec"] = float(f[f"{rule}_breakpoint"] - x[i_c])
            rec[tag] = f
        if yu is not None:
            rec["fit_companion"] = fit_window(x[lo:hi + 1], yu[lo:hi + 1])
            if rec["fit_companion"].get("status") == "ok":
                rec["fit_companion"]["kink_minus_cross_dec"] = float(rec["fit_companion"]["breakpoint"] - x[i_c])
        if i_c - lo >= 4:
            A = np.vstack([x[lo:i_c + 1], np.ones(i_c - lo + 1)]).T; co = np.linalg.lstsq(A, y[lo:i_c + 1], rcond=None)[0]
            rec["plateau_rms"] = float(np.sqrt(np.mean((y[lo:i_c + 1] - A @ co) ** 2))); rec["plateau_slope_per_dec"] = float(co[0])
        # the fall's width in decades: from the heat's crossing of 10 percent to 90 percent of the step (the window's start level to the plateau after the fall,
        # read as the median over the 5 points after the steepest point), a rate-invariant shape quantity (the brief's question: what the resolution depends on)
        y_hi = float(y[lo]); y_lo = float(np.median(y[j_st:min(j_st + 5, n)])); size = y_hi - y_lo
        if size > 0.01:
            seg = y[lo:min(j_st + 5, n)]; xs = x[lo:min(j_st + 5, n)]
            i10 = np.where(seg <= y_hi - 0.1 * size)[0]; i90 = np.where(seg <= y_hi - 0.9 * size)[0]
            if i10.size and i90.size:
                rec["fall_width_10_90_dec"] = float(xs[i90[0]] - xs[i10[0]]); rec["fall_10_minus_cross_dec"] = float(xs[i10[0]] - x[i_c]); rec["fall_90_minus_cross_dec"] = float(xs[i90[0]] - x[i_c])
                rec["fall_50_minus_cross_dec"] = float(xs[np.where(seg <= y_hi - 0.5 * size)[0][0]] - x[i_c])
        steps.append(rec); starts.append(lo)
    for k in range(len(steps)):
        steps[k]["name_previous"] = steps[k - 1]["name"] if k else None
    # the plateau-to-plateau coefficients: between consecutive windows' starts (the first from index 0 to the second window's start) and the last to the end
    coefs = []
    bounds = starts + [n - 1]
    for k in range(len(bounds) - 1):
        a, b = bounds[k], bounds[k + 1]
        de = e_tot[b] - e_tot[a]; der = e_rms[b] - e_rms[a]
        coefs.append(dict(step_order=k + 1, name=cr[k][1]["name"] if k < len(cr) else None, from_step=int(st[a]), to_step=int(st[b]), dheat=float(y[a] - y[b]), de_tot=float(de), de_rms=float(der),
                          k_tot=(float((y[a] - y[b]) / de) if de > 0.01 else None), k_rms=(float((y[a] - y[b]) / der) if der > 0.01 else None),
                          k_tot_companion=(float((yu[a] - yu[b]) / de) if (yu is not None and de > 0.01 and np.isfinite(yu[a]) and np.isfinite(yu[b])) else None)))
    return steps, coefs


def nearest_finite(yu, i):
    """The companion's value at index i or the nearest finite one (the companion runs every fourth checkpoint at N_h 784)."""
    if yu is None:
        return float("nan")
    ok = np.where(np.isfinite(yu))[0]
    if not ok.size:
        return float("nan")
    return float(yu[ok[np.argmin(np.abs(ok - i))]])


def read_row2(rid, overlaps=False):
    base = AN.read_row(rid, overlaps=overlaps)
    row = AN.load_row(rid); c = row["cols"]; n = row["n"]; nv, nh = row["n_v"], row["n_h"]
    st = c["step"]; x = np.log10(st + 10.0)
    y = c["sig_sigma_lin_cv"] / c["sig_sigma_lin_cv"][0]
    yu = None
    if "unif_lin_cv" in c and np.isfinite(c["unif_lin_cv"][0]) and abs(c["unif_lin_cv"][0]) > 1e-3 * abs(c["sig_sigma_lin_cv"][0]):
        yu = c["unif_lin_cv"] / c["unif_lin_cv"][0]      # on a diagonal shape the uniform-gain companion's heat flow is zero (beta_h = beta_v): no companion reading
    e_tot = c["e_tot"]
    dchi = [np.maximum(c[f"chi_p{j}"] - c[f"chi_p{j}"][0], 0.0) for j in range(1, 5)]; dchih = [np.maximum(c[f"chih_p{j}"] - c[f"chih_p{j}"][0], 0.0) for j in range(1, 5)]
    e_rms = sum(np.sqrt(a * b) for a, b in zip(dchi, dchih)) / math.sqrt(nv * nh)
    out = dict(base)
    out["rate_factor"] = row["cfg"].get("twomode", {}).get("rate_factor", 0.1); out["rate"] = row["cfg"]["rate"]
    out["chi_schedule"] = row["cfg"]["setting"]["chi_schedule"]
    # the counts side by side
    counts = dict(timemean=c["n_modes_cvh"].astype(int))
    for key, col in (("hop_pw", "n_hop_pw"), ("hop_dd", "n_hop_dd")):
        if col in c and np.all(np.isfinite(c[col])):
            counts[key] = c[col].astype(int)
    counts["rms_pw"] = np.array([sum(1 for j in range(4) if np.sqrt(dchi[j][i] * dchih[j][i]) / math.sqrt(nv * nh) > E_ON) for i in range(n)])
    cnt_out = {}
    for key, cnt in counts.items():
        on = count_onsets(cnt)
        cnt_out[key] = dict(max=int(cnt.max()), end=int(cnt[-1]), onset_steps={k: (int(st[i]) if i is not None else None) for k, i in on.items()}, onset_index=on,
                            flicker={k: flicker(cnt, i, k) for k, i in on.items() if i is not None})
    # the lag of the time-mean count behind the hop count per value
    if "hop_pw" in cnt_out:
        cnt_out["timemean_minus_hop_dec"] = {k: (float(x[cnt_out["timemean"]["onset_index"][k]] - x[cnt_out["hop_pw"]["onset_index"][k]]) if (cnt_out["timemean"]["onset_index"][k] is not None and cnt_out["hop_pw"]["onset_index"][k] is not None) else None) for k in range(1, 7)}
    out["counts"] = cnt_out
    # the directions and the step reader on both bases
    out["steps"] = {}; out["coefficients"] = {}; out["direction_crossings"] = {}
    for basis in ("dd", "pw"):
        dirs = directions(c, basis, nv, nh)
        if not dirs:
            continue
        out["direction_crossings"][basis] = {d["name"]: dict(cross_step=(int(st[held(d["gain"] >= 1.0)]) if held(d["gain"] >= 1.0) is not None else None), amp_onset_step=(int(st[held(d["amp"] > E_ON)]) if held(d["amp"] > E_ON) is not None else None),
                                                            chi2x_step=(int(st[held(d["chi"] >= 2 * d["chi"][0])]) if held(d["chi"] >= 2 * d["chi"][0]) is not None else None), amp_end=float(d["amp"][-1]), gain_end=float(d["gain"][-1]), gain_max=float(np.nanmax(d["gain"])),
                                                            hops_end=(float(d["hops"][-1]) if d.get("hops") is not None else None), occ_end=(float(d["occ"][-1]) if d.get("occ") is not None else None), out_end=(float(d["out"][-1]) if d.get("out") is not None else None)) for d in dirs}
        steps, coefs = step_reader(x, y, st, dirs, e_tot, e_rms, yu=yu)
        out["steps"][basis] = steps; out["coefficients"][basis] = coefs
    # the coefficient predictions: Part X's uniform-mode k_e and the measured-variance form from the node chain at the init
    co = DT.coefficients(nv, nh); out["k_e_uniform"] = float(co["k_e_onset"]); out["k_e_saturated"] = float(co["k_e_saturated"])
    npf = row["dir"] / "node_points.json"
    if npf.exists():
        npts = jload(npf); p0 = npts.get("0")
        if p0:
            r = DT.r_eff(nv, nh, V0_v=p0["var_v_mean"], V0_h=p0["var_h_mean"]); out["k_e_measured_variance"] = float(DT.ALPHA * (math.sqrt(r) + 1 / math.sqrt(r)))
            out["bulk_variances_init"] = dict(var_v=p0["var_v_mean"], var_h=p0["var_h_mean"], V0_v=p0["V0_v_mean"], V0_h=p0["V0_h_mean"], r_eff=float(r), r_bare=float(math.sqrt(nv / nh)), r_meas_P=p0.get("r_meas"))
        out["node_points"] = {s: {k: v for k, v in p.items() if k in ("Q_over_Q0", "Q_full_node_over_Q0", "Q_pred_form_over_Q0", "first_order_node", "first_order_uniform", "var_v_mean", "var_h_mean", "q_v", "q_h", "e_tot", "n_modes_cvh", "identity")} for s, p in npts.items()}
    out["heat_min"] = float(np.nanmin(y)); out["heat_argmin_step"] = int(st[int(np.nanargmin(y))]); out["companion_end"] = nearest_finite(yu, n - 1)
    out["diagonal"] = bool(nv == nh); out["companion_init_sigma_lin"] = float(c["unif_lin_cv"][0]) if "unif_lin_cv" in c else None; out["circuit_init_sigma_lin"] = float(c["sig_sigma_lin_cv"][0])
    # the Binder-like ratio of each W pair's per-sweep amplitude, R_v = mabs^2 / <q^2> (2 / pi = 0.64 for a Gaussian paramagnet, 1 for two narrow wells), from the
    # recorded pooled mabs (per spin), the pooled chi and the occupancy (<q^2> = chi + mmean^2, mmean = occ mabs); read at the hop count's onsets and the end
    if "mabs_pw1_v" in c:
        Rv = {}
        for j in range(1, 9):
            if f"mabs_pw{j}_v" not in c:
                break
            m = c[f"mabs_pw{j}_v"] * math.sqrt(nv); Rv[j] = m ** 2 / (c[f"chi_p{j}"] + c[f"occ_pw{j}_v"] ** 2 * m ** 2)
        hop_on = out["counts"].get("hop_pw", {}).get("onset_index", {})
        gated = np.zeros(n, int)
        for j, r in Rv.items():
            gated += ((c[f"hop_p{j}"] > E_ON) & (r > 0.8)).astype(int)
        on_g = count_onsets(gated)
        out["counts"]["hop_pw_R0.8"] = dict(max=int(gated.max()), end=int(gated[-1]), onset_steps={k: (int(st[i]) if i is not None else None) for k, i in on_g.items()}, onset_index=on_g,
                                            note="the hop count gated by the Binder-like ratio R_v > 0.8 (two wells dominant); a hopping direction with partial wells reads R 0.67 to 0.85")
        out["binder_ratio_pw"] = {j: dict(end=float(r[-1]), max=float(np.nanmax(r)), at_hop_onsets={k: (float(r[i]) if i is not None else None) for k, i in hop_on.items()}, hop_end=float(c[f"hop_p{j}"][-1])) for j, r in Rv.items()}
        out["pairs_rotated_note"] = "W's singular pairs can change order late in a row (Part AL): a pair's end amplitude is not the direction's; the counts and the early crossings are unaffected"
    return out


def read_landed(rid):
    """Part AZ's 0.1x row read by this scout's step reader on W's pairs (no data-direction columns there)."""
    saved = TM.ROOT; TM.ROOT = TM2.LANDED
    try:
        base = AN.read_row(rid, overlaps=False)
        row = AN.load_row(rid)
    finally:
        TM.ROOT = saved
    c = row["cols"]; n = row["n"]; nv, nh = row["n_v"], row["n_h"]; st = c["step"]; x = np.log10(st + 10.0)
    y = c["sig_sigma_lin_cv"] / c["sig_sigma_lin_cv"][0]
    yu = c["unif_lin_cv"] / c["unif_lin_cv"][0] if ("unif_lin_cv" in c and np.isfinite(c["unif_lin_cv"][0])) else None
    dchi = [np.maximum(c[f"chi_p{j}"] - c[f"chi_p{j}"][0], 0.0) for j in range(1, 5)]; dchih = [np.maximum(c[f"chih_p{j}"] - c[f"chih_p{j}"][0], 0.0) for j in range(1, 5)]
    e_rms = sum(np.sqrt(a * b) for a, b in zip(dchi, dchih)) / math.sqrt(nv * nh)
    dirs = directions(c, "pw", nv, nh)
    steps, coefs = step_reader(x, y, st, dirs, c["e_tot"], e_rms, yu=yu)
    out = dict(id=rid, rate_factor=0.1, n_v=nv, n_h=nh, seed=row["seed"], steps={"pw": steps}, coefficients={"pw": coefs}, chi_schedule=row["cfg"]["setting"]["chi_schedule"],
               direction_crossings={"pw": {d["name"]: dict(cross_step=(int(st[held(d["gain"] >= 1.0)]) if held(d["gain"] >= 1.0) is not None else None)) for d in dirs}},
               k_e_secant_first_e02=base.get("k_e_secant_first_e02"), counts=dict(timemean=dict(onset_steps=base["onset_steps"])), heat_end=base["heat_end"], e_tot_end=base["e_tot_end"])
    return out


def part3_table():
    rows = []
    for p in sorted((TM2.ROOT / "part3").glob("*.json")):
        r = jload(p)
        for s, f in r["forms"].items():
            rows.append(dict(id=r["id"], seed=r["seed"], step=int(s), heat=f["heat_measured"], e_tot=f["e_tot"], k_meas=f["k_e_measured"], q_v=f["q_v"], q_h=f["q_h"],
                             forms={k: v["over_init"] for k, v in f["forms"].items()}, k_forms={k: v["k_e"] for k, v in f["forms"].items()}, identity=f["identity"], r_meas=f["r_meas"], var_v=f["var_v_mean"], var_h=f["var_h_mean"],
                             ident_train=r["training_identity"].get(s)))
    return rows


def cmd_analyze(a):
    ids = sorted(p.parent.name for p in (TM2.ROOT / "runs").glob("*/metrics.csv") if "bench" not in p.parent.name and "replayAZ" not in p.parent.name)
    (TM2.ROOT / "readings").mkdir(exist_ok=True); (TM2.ROOT / "readings_landed").mkdir(exist_ok=True)
    rows = []
    for rid in ids:
        try:
            r = read_row2(rid, overlaps=bool(getattr(a, "overlaps", False)))
        except Exception as ex:                      # noqa: BLE001
            import traceback; traceback.print_exc(); print(rid, "failed", repr(ex)); continue
        jdump(r, TM2.ROOT / "readings" / f"{rid}.json"); rows.append(r)
        cs = r["counts"]
        print(f"{rid}: done {r['done']} steps {r['last_step']} rate {r['rate_factor']} counts timemean {cs['timemean']['onset_steps']} hop {cs.get('hop_dd', {}).get('onset_steps')} heat_end {r['heat_end']:.3f} k_e1 {(r['k_e_secant_first_e02'] or {}).get('k_e', float('nan')):.2f}")
        for basis in r["steps"]:
            for s_ in r["steps"][basis]:
                f = s_.get("fit", {})
                print(f"   [{basis}] dir {s_['order']} {s_['name']} cross {s_['cross_step']} spacing {s_['spacing_dec_from_previous']} window {s_['window']} size {s_['step_size']:.3f} kink-cross {f.get('kink_minus_cross_dec')} z {f.get('z')} fac {f.get('factor')} clause {f.get('kink_clause')} z3 {f.get('z3_latency_dec')} z3f3 {f.get('z3f3_latency_dec')}")
    landed = []
    for rid in LANDED_IDS:
        try:
            r = read_landed(rid); jdump(r, TM2.ROOT / "readings_landed" / f"{rid}.json"); landed.append(r)
        except Exception as ex:                      # noqa: BLE001
            print(rid, "landed failed", repr(ex))
    p3 = part3_table()
    an = dict(generated=utcnow(), rows=rows, landed_rows=landed, part3=p3, clauses=clauses(rows, landed, p3))
    jdump(an, TM2.ROOT / "analysis.json")
    (TM2.ROOT / "tables.md").write_text(tables(rows, landed, p3, an["clauses"]))
    print(json.dumps(an["clauses"], indent=1, default=float)[:4000])


def clauses(rows, landed, p3):
    def frac(lst, cond):
        return (sum(1 for r in lst if cond(r)), len(lst))
    done = [r for r in rows if r["done"]]
    p1 = [r for r in done if r["dataset"] == "fashion14" and r["protocol"] == "r003"]
    p2 = [r for r in done if r["dataset"] == "fashion28" and "pilot" not in r["protocol"]]
    out = {}
    # P1a: the crossings at 3.3x the 0.1x steps within 30 percent, per direction (the pw basis on both)
    L = {r["seed"]: r for r in landed}
    ratios = []
    for r in p1:
        l = L.get(r["seed"])
        if not l:
            continue
        for name in ("p1", "p2", "p3"):
            a = r["direction_crossings"].get("pw", {}).get(name, {}).get("cross_step"); b = l["direction_crossings"]["pw"].get(name, {}).get("cross_step")
            if a and b:
                ratios.append(dict(seed=r["seed"], name=name, ratio=a / b, step_003=a, step_01=b))
    out["P1a_ratios"] = ratios; out["P1a_within_30pct_of_3.33"] = (sum(1 for q in ratios if abs(q["ratio"] / (1 / 0.3) - 1) <= 0.3), len(ratios))
    # P1b: the spacing in decades within 0.10 of the 0.1x value; the second step's clause; the third step within 0.1 decades with the clause
    sp = []
    for r in p1:
        l = L.get(r["seed"])
        for s_ in r["steps"].get("pw", []):
            if s_["order"] >= 2 and l:
                ls = [t for t in l["steps"]["pw"] if t["order"] == s_["order"]]
                if ls:
                    sp.append(dict(seed=r["seed"], order=s_["order"], spacing_003=s_["spacing_dec_from_previous"], spacing_01=ls[0]["spacing_dec_from_previous"]))
    out["P1b_spacings"] = sp; out["P1b_spacing_within_0.1dec"] = (sum(1 for q in sp if abs(q["spacing_003"] - q["spacing_01"]) <= 0.1), len(sp))
    for basis in ("pw", "dd"):
        for order in (2, 3):
            ss = [t for r in p1 for t in r["steps"].get(basis, []) if t["order"] == order]
            out[f"P1b_{basis}_step{order}_kink_clause"] = frac(ss, lambda t: t.get("fit", {}).get("kink_clause", False))
            out[f"P1b_{basis}_step{order}_kink_within_0.1dec"] = frac(ss, lambda t: abs(t.get("fit", {}).get("kink_minus_cross_dec", 9)) <= 0.1)
            out[f"P1c_{basis}_step{order}_z3_fired_within_0.1dec_after"] = frac(ss, lambda t: t.get("fit", {}).get("z3_fired", False) and -0.1 <= t["fit"].get("z3_latency_dec", 9) <= 0.1)
            out[f"P1c_{basis}_step{order}_z3f3_fired_within_0.15dec_after"] = frac(ss, lambda t: t.get("fit", {}).get("z3f3_fired", False) and -0.15 <= t["fit"].get("z3f3_latency_dec", 9) <= 0.15)
    ssl = [t for r in landed for t in r["steps"]["pw"] if t["order"] == 2]
    out["P1b_landed_01x_step2_kink_clause"] = frac(ssl, lambda t: t.get("fit", {}).get("kink_clause", False))
    ssl3 = [t for r in landed for t in r["steps"]["pw"] if t["order"] == 3]
    out["P1b_landed_01x_step3_kink_clause"] = frac(ssl3, lambda t: t.get("fit", {}).get("kink_clause", False))
    # P1e: the first secant 1.5 to 1.8; the later steps' coefficients within 1.5x of the first
    out["P1e_secant_in_1.5_1.8"] = frac([r for r in p1 if r["k_e_secant_first_e02"]], lambda r: 1.5 <= r["k_e_secant_first_e02"]["k_e"] <= 1.8)
    cf = [(r, q) for r in p1 for q in r["coefficients"].get("pw", []) if q["step_order"] >= 2 and q["k_tot"] is not None and r["k_e_secant_first_e02"]]
    out["P1e_later_steps_within_1.5x_of_first"] = (sum(1 for r, q in cf if 1 / 1.5 <= q["k_tot"] / r["k_e_secant_first_e02"]["k_e"] <= 1.5), len(cf))
    # P2
    out["P2a_hop_count_4_by_100000"] = frac(p2, lambda r: (r["counts"].get("hop_pw", {}).get("onset_steps", {}).get(4) or 10 ** 9) <= 100000)
    out["P2a_hop_count_5_by_150000"] = frac(p2, lambda r: (r["counts"].get("hop_pw", {}).get("onset_steps", {}).get(5) or 10 ** 9) <= 150000)
    out["P2a_hop_count_3_by_100000"] = frac(p2, lambda r: (r["counts"].get("hop_pw", {}).get("onset_steps", {}).get(3) or 10 ** 9) <= 100000)
    out["P2a_timemean_lag_dec"] = [r["counts"].get("timemean_minus_hop_dec") for r in p2]
    ss2 = [t for r in p2 for t in r["steps"].get("pw", []) if t["order"] >= 2 and (t["spacing_dec_from_previous"] or 0) >= 0.4]
    out["P2b_spaced_steps_kink_within_0.1dec"] = frac(ss2, lambda t: abs(t.get("fit", {}).get("kink_minus_cross_dec", 9)) <= 0.1)
    out["P2b_spaced_steps_kink_clause"] = frac(ss2, lambda t: t.get("fit", {}).get("kink_clause", False))
    out["P2b_spaced_steps_z3_within_0.1dec"] = frac(ss2, lambda t: t.get("fit", {}).get("z3_fired", False) and -0.1 <= t["fit"].get("z3_latency_dec", 9) <= 0.1)
    cf2 = [(r, q) for r in p2 for q in r["coefficients"].get("pw", []) if q["step_order"] >= 2 and q["k_tot"] is not None and r["k_e_secant_first_e02"]]
    out["P2c_later_steps_within_1.5x_of_first"] = (sum(1 for r, q in cf2 if 1 / 1.5 <= q["k_tot"] / r["k_e_secant_first_e02"]["k_e"] <= 1.5), len(cf2))
    out["P2c_first_secant_within_25pct_of_uniform"] = frac([r for r in p2 if r["k_e_secant_first_e02"]], lambda r: abs(r["k_e_secant_first_e02"]["k_e"] / r["k_e_uniform"] - 1) <= 0.25)
    out["P2c_measured_variance_k_e"] = [r.get("k_e_measured_variance") for r in p2]
    # P3
    out["P3a_identity_1e-10"] = (sum(1 for q in p3 if abs(q["identity"]["sigma_lin_raw_diff"]) <= 1e-10 * max(abs(q["heat"]), 1e-30) and abs(q["identity"]["e_tot_diff"]) <= 1e-10), len(p3))
    on = [q for q in p3 if q["step"] > 0]
    out["P3b_full_node_within_0.10"] = (sum(1 for q in on if q["forms"].get("Q_full_node_over_Q0") is not None and abs(q["forms"]["Q_full_node_over_Q0"] - q["heat"]) <= 0.10), len(on))
    out["P3b_pred_form_within_0.10"] = (sum(1 for q in on if q["forms"].get("Q_pred_form_over_Q0") is not None and abs(q["forms"]["Q_pred_form_over_Q0"] - q["heat"]) <= 0.10), len(on))
    out["P3b_first_order_uniform_within_0.10"] = (sum(1 for q in on if q["forms"].get("first_order_uniform") is not None and abs(q["forms"]["first_order_uniform"] - q["heat"]) <= 0.10), len(on))
    return out


def fmt(v, d=3):
    if v is None:
        return "none"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    try:
        return f"{float(v):.{d}f}"
    except (TypeError, ValueError):
        return str(v)


def tables(rows, landed, p3, cl):
    L = ["# Tables (task clln-e4-rkm-twomode-2)", "", f"generated {utcnow()}", "", "## Rows", "",
         "| row | done | steps | rate | time-mean count: max (onsets 1 / 2 / 3 / 4 / 5) | hop count (W pairs): max (onsets) | hop count (data dirs): max (onsets) | time-mean minus hop (dec) per value | heat end, companion | e_tot end | k_e secant | k_e uniform, measured-variance |", "|" + "---|" * 12]
    for r in rows:
        cs = r["counts"]
        def ons(key):
            o = cs.get(key)
            return "none" if not o else f"{o['max']} ({' / '.join(str(o['onset_steps'][k]) for k in range(1, 6))})"
        lag = cs.get("timemean_minus_hop_dec") or {}
        ke1 = r["k_e_secant_first_e02"]["k_e"] if r["k_e_secant_first_e02"] else None
        L.append(f"| {r['id']} | {r['done']} | {r['last_step']} | {r['rate_factor']} | {ons('timemean')} | {ons('hop_pw')} | {ons('hop_dd')} | {', '.join(fmt(lag.get(k), 2) for k in range(1, 6))} | {fmt(r['heat_end'])}, {fmt(r.get('companion_end'))} | {fmt(r['e_tot_end'])} | {fmt(ke1, 2)} | {fmt(r['k_e_uniform'], 2)}, {fmt(r.get('k_e_measured_variance'), 2)} |")
    L += ["", "## The direction crossings (node-weighted gain crossing 1, held 3; the amplitude onset at E_ON; chi at 2x its init) on the data directions and on W's pairs", "",
          "| row | basis | direction | gain crossing | amplitude onset | chi 2x | amp end | gain end | hops per chain per 1000 (end) | occupancy (end) | outside band (end) |", "|" + "---|" * 11]
    for r in rows:
        for basis, dd in r["direction_crossings"].items():
            for name, d in dd.items():
                L.append(f"| {r['id']} | {basis} | {name} | {d['cross_step']} | {d['amp_onset_step']} | {d['chi2x_step']} | {fmt(d['amp_end'])} | {fmt(d['gain_end'], 2)} | {fmt(d.get('hops_end'), 1)} | {fmt(d.get('occ_end'), 2)} | {fmt(d.get('out_end'), 2)} |")
    L += ["", "## The steps per direction (the step reader: window from the previous direction's saturation to the steepest point of the fall plus two; the fit, the kink clause, the detector)", "",
          "| row | basis | order | direction | onset (kind) | spacing from previous (dec, updates) | window | points before crossing | step size | fall 10 to 90 (dec; 10 and 90 from the onset) | kink minus crossing (dec) | z | factor | clause | z3 latency (dec, ckpts) | z3f3 latency (dec, ckpts) | every other checkpoint: kink, z, clause, z3 latency | plateau rms, slope | companion: kink, z, factor |", "|" + "---|" * 19]
    for r in rows + landed:
        for basis, steps in r["steps"].items():
            for s_ in steps:
                f = s_.get("fit", {}); f2 = s_.get("fit_sub2", {}); fc = s_.get("fit_companion", {})
                L.append(f"| {r['id']} | {basis} | {s_['order']} | {s_['name']} | {s_['cross_step']} ({s_['onset_kind']}) | {fmt(s_['spacing_dec_from_previous'], 2)}, {s_['spacing_updates_from_previous']} | {s_['window']} | {s_['n_before_cross']} | {fmt(s_['step_size'])} | {fmt(s_.get('fall_width_10_90_dec'), 2)} ({fmt(s_.get('fall_10_minus_cross_dec'), 2)}, {fmt(s_.get('fall_90_minus_cross_dec'), 2)}) | {fmt(f.get('kink_minus_cross_dec'))} | {fmt(f.get('z'), 1)} | {fmt(f.get('factor'), 2)} | {f.get('kink_clause')} | "
                         f"{fmt(f.get('z3_latency_dec'))}, {f.get('z3_latency_checkpoints')} | {fmt(f.get('z3f3_latency_dec'))}, {f.get('z3f3_latency_checkpoints')} | {fmt(f2.get('kink_minus_cross_dec'))}, {fmt(f2.get('z'), 1)}, {f2.get('kink_clause')}, {fmt(f2.get('z3_latency_dec'))} | {fmt(s_.get('plateau_rms'), 4)}, {fmt(s_.get('plateau_slope_per_dec'))} | {fmt(fc.get('kink_minus_cross_dec'))}, {fmt(fc.get('z'), 1)}, {fmt(fc.get('factor'), 2)} |")
    L += ["", "## The plateau-to-plateau coefficients per step (the heat's fall between consecutive windows' starts over the ordered energy's rise; time-mean e_tot and rms energies; the companion on e_tot)", "",
          "| row | basis | step | direction | from, to (steps) | dheat | de_tot | de_rms | k on e_tot | k on e_rms | companion k | first secant | uniform k_e | measured-variance k_e |", "|" + "---|" * 14]
    for r in rows + landed:
        ke1 = r["k_e_secant_first_e02"]["k_e"] if r.get("k_e_secant_first_e02") else None
        for basis, coefs in r["coefficients"].items():
            for q in coefs:
                L.append(f"| {r['id']} | {basis} | {q['step_order']} | {q['name']} | {q['from_step']}, {q['to_step']} | {fmt(q['dheat'])} | {fmt(q['de_tot'])} | {fmt(q['de_rms'])} | {fmt(q['k_tot'], 2)} | {fmt(q['k_rms'], 2)} | {fmt(q['k_tot_companion'], 2)} | {fmt(ke1, 2)} | {fmt(r.get('k_e_uniform'), 2)} | {fmt(r.get('k_e_measured_variance'), 2)} |")
    L += ["", "## Part 3: the per-node forms on Part AZ's (196, 784) rows at the onsets and the end (every form over its init; the measured heat sigma_lin / sigma_lin(0) from the landed metrics)", "",
          "| row | step | measured heat | e_tot | k measured | q_v, q_h | Q node (the node chain's own heat) | full per-node form | source-freezing form | first-order per-node | first-order uniform | plain per-node | k of the full form | identity (sigma_lin, e_tot diff) | training identity (e_tot landed minus replay) |", "|" + "---|" * 15]
    for q in p3:
        fo = q["forms"]; kf = q["k_forms"]; it = q.get("ident_train") or {}
        L.append(f"| {q['id']} | {q['step']} | {fmt(q['heat'])} | {fmt(q['e_tot'])} | {fmt(q['k_meas'], 2)} | {fmt(q['q_v'], 2)}, {fmt(q['q_h'], 2)} | {fmt(fo.get('Q_over_Q0'))} | {fmt(fo.get('Q_full_node_over_Q0'))} | {fmt(fo.get('Q_pred_form_over_Q0'))} | {fmt(fo.get('first_order_node'))} | {fmt(fo.get('first_order_uniform'))} | {fmt(fo.get('Q_plain_node_over_Q0'))} | {fmt(kf.get('Q_full_node_over_Q0'), 2)} | {q['identity']['sigma_lin_raw_diff']:.1e}, {q['identity']['e_tot_diff']:.1e} | {fmt((it.get('e_tot_landed') or 0) - (it.get('e_tot_replay') or 0), 12) if it else 'none'} |")
    L += ["", "## Clauses (met, of)", ""] + [f"- {k}: {v}" for k, v in cl.items()]
    return "\n".join(L) + "\n"


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (TM2.ROOT / "figures").mkdir(exist_ok=True)
    ids = sorted(p.parent.name for p in (TM2.ROOT / "runs").glob("*/metrics.csv") if "bench" not in p.parent.name and "replayAZ" not in p.parent.name)
    groups = {}
    for rid in ids:
        row = AN.load_row(rid); groups.setdefault((row["dataset"], row["n_h"], row["protocol"]), []).append(row)
    for (ds, nh, proto), rows in groups.items():
        fig, ax = plt.subplots(4, 1, figsize=(10, 13), sharex=True)
        for row in rows:
            c = row["cols"]; st = c["step"] + 10; lab = f"s{row['seed']}"
            ax[0].plot(st, c["sig_sigma_lin_cv"] / c["sig_sigma_lin_cv"][0], "-", label=f"{lab} circuit")
            if "unif_lin_cv" in c and np.isfinite(c["unif_lin_cv"][0]):
                ok = np.isfinite(c["unif_lin_cv"]); ax[0].plot(st[ok], c["unif_lin_cv"][ok] / c["unif_lin_cv"][0], ":", label=f"{lab} companion")
            ax[1].plot(st, c["n_modes_cvh"], "-", label=f"{lab} time-mean")
            if "n_hop_pw" in c:
                ax[1].plot(st, c["n_hop_pw"] + 0.05, "--", label=f"{lab} hop (W pairs)"); ax[1].plot(st, c["n_hop_dd"] - 0.05, ":", label=f"{lab} hop (data dirs)")
            for j in range(TM2.N_DATA_DIRS):
                if f"dd{j}_e_hop" in c:
                    ax[2].plot(st, c[f"dd{j}_e_hop"], "-" if row["seed"] == 0 else "--", label=f"{lab} {DD_NAMES[j]}" if row["seed"] == 0 else None)
                    ax[3].plot(st, c[f"dd{j}_gain"], "-" if row["seed"] == 0 else "--", label=f"{lab} {DD_NAMES[j]}" if row["seed"] == 0 else None)
            rd = TM2.ROOT / "readings" / f"{row['id']}.json"
            if rd.exists():
                r = jload(rd)
                for name, d in r["direction_crossings"].get("dd", r["direction_crossings"].get("pw", {})).items():
                    if d["cross_step"]:
                        for axx in ax:
                            axx.axvline(d["cross_step"] + 10, color="k", alpha=0.2, lw=0.8)
        ax[0].set_ylabel("heat sigma_lin / sigma_lin(0)"); ax[0].set_xscale("log"); ax[0].legend(fontsize=7)
        ax[1].set_ylabel("counts"); ax[1].legend(fontsize=7)
        ax[2].set_ylabel("e_hop per data direction"); ax[2].axhline(E_ON, color="r", lw=0.6); ax[2].set_yscale("log"); ax[2].legend(fontsize=7)
        ax[3].set_ylabel("node-weighted gain"); ax[3].axhline(1.0, color="r", lw=0.6); ax[3].set_xlabel("update + 10"); ax[3].legend(fontsize=7)
        ax[0].set_title(f"{ds} N_h {nh} {proto}; vertical lines: the data directions' gain crossings")
        fig.tight_layout(); fig.savefig(TM2.ROOT / "figures" / f"{ds}_h{nh}_{proto}.png", dpi=110); plt.close(fig)
        print("figure", ds, nh, proto)
    # Part 3: the forms against the measured heat
    p3 = part3_table()
    if p3:
        fig, ax = plt.subplots(1, 1, figsize=(7, 5))
        for sd in sorted({q["seed"] for q in p3}):
            qs = sorted([q for q in p3 if q["seed"] == sd], key=lambda q: q["step"])
            x = [q["step"] + 10 for q in qs]
            ax.plot(x, [q["heat"] for q in qs], "o-", label=f"s{sd} measured")
            for key, ls in (("Q_full_node_over_Q0", "s--"), ("Q_pred_form_over_Q0", "^:"), ("first_order_uniform", "x-.")):
                ax.plot(x, [q["forms"].get(key) for q in qs], ls, label=f"s{sd} {key}" if sd == 0 else None, alpha=0.7)
        ax.set_xscale("log"); ax.set_xlabel("update + 10"); ax.set_ylabel("Q / Q_0"); ax.legend(fontsize=7); ax.set_title("Part 3: the per-node forms on Part AZ's (196, 784) rows")
        fig.tight_layout(); fig.savefig(TM2.ROOT / "figures" / "part3_forms.png", dpi=110); plt.close(fig); print("figure part3")
