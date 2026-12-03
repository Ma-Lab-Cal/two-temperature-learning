"""Part 3 of task clln-e4-rkm-dissip-theory: the second-transition reader of the dissipation scout's Part 3, rewritten, on the landed series.

The old reader (experiments/e4_rkm_dissipation.py kink_of_row, "second"): the window ran from the FIRST mode's chi peak to 1.5x past the chi_u2 peak, and
the two-segment fit of sigma against w_eff along u2 was taken in it. On shapes whose first fall is long (ratio 16 with the larger layer visible; N 500 at
ratio 4) that window spans the first transition's tail, where sigma against w2 is still steep, and the fit's breakpoint lands on the tail (the misfires).
The new reader: the window starts at the first mode's SATURATION, the first checkpoint at which the 3-point-smoothed first-mode ordered energy e_1 = m_1 m_1h
is within 5 percent of its plateau (the maximum of the smoothed e_1 up to the chi_u2 peak), and ends 1.5x its length past the chi_u2 peak. In that window:
the two-segment fits of sigma, sigma_lin and sigma per flip against w2; the breakpoint against the chi_u2 peak and against the u2 onset w2 = 1; the after-slope
against the first break's after-slope (both relative to sigma_init); the law's k on e = e_1 + e_2 inside the window against the first window's k. The old
reader's numbers are kept beside the new in the table. Also here: the `analyze`, `tables` and `figures` commands of the whole task.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments import e4_rkm_dissip_theory as T                      # noqa: E402
from experiments import e4_rkm_noneq as NQ                              # noqa: E402

SAT_FRAC = 0.95


def smooth3(y):
    y = np.asarray(y, dtype=float); k = np.convolve(y, np.ones(3) / 3.0, mode="same"); k[0] = y[0]; k[-1] = y[-1]; return k


def chi2_peak_after(S, i_from):
    """The chi_u2 peak after index i_from (the old reader's rule: the argmax of the 3-point-smoothed chi2 after the first peak)."""
    chi2 = S["chi2"][i_from:]
    if chi2.size < 5:
        return None, None
    k = smooth3(chi2); j = int(np.nanargmax(k))
    return i_from + j, bool(j >= chi2.size - 3)


def second_onset_pred(m1v, m1h, V0=None):
    """The second mode's onset under the frozen first mode: the loop gain of mode 2 is w2^2 rho_v rho_h with rho_L = exp(-(erfinv m_1L)^2)
    sqrt((1 + V0) / (1 + V0 (1 - m_1O^2))) (each layer's linear-response slope with mode 1 frozen, its own saturation times the bulk variance reduced by the
    sourcing layer's frozen fraction), so the onset sits at w2 = (rho_v rho_h)^(-1/2) >= 1. Returns (w2_onset, rho_v, rho_h); V0 the bare paramagnetic
    link variance T.V0_BARE by default; the magnetizations are clipped at 0.999 as the reader stores them."""
    from scipy.special import erfinv
    V0 = T.V0_BARE if V0 is None else V0
    m1v = min(abs(float(m1v)), 0.999); m1h = min(abs(float(m1h)), 0.999)
    rho_v = math.exp(-erfinv(m1v) ** 2) * math.sqrt((1 + V0) / (1 + V0 * (1 - m1h ** 2)))
    rho_h = math.exp(-erfinv(m1h) ** 2) * math.sqrt((1 + V0) / (1 + V0 * (1 - m1v ** 2)))
    return 1.0 / math.sqrt(rho_v * rho_h), rho_v, rho_h


def second_reader(S, nv, nh, row):
    """The new second-transition reading of one series (S the dissipation scout's series dict as arrays): the saturation index of mode 1, the window, the fits."""
    st = S["step"]; e1 = S["m1"] * S["m1h"]; e2 = S["m2"] * S["m2h"]; e = e1 + e2
    first = (row or {}).get("first", {}); pk_step = first.get("chi_peak_step")
    if not pk_step:
        return dict(status="no first peak")
    i_pk = int(np.searchsorted(st, pk_step))
    j_pk2, at_end = chi2_peak_after(S, i_pk)
    if j_pk2 is None:
        return dict(status="no second peak")
    e1s = smooth3(e1)
    plateau = float(np.nanmax(e1s[: j_pk2 + 1]))
    cand = np.where(e1s[: j_pk2 + 1] >= SAT_FRAC * plateau)[0]
    i_sat = int(cand[0]) if cand.size else i_pk
    i_sat = max(i_sat, i_pk)                                 # never before the first chi peak
    n_win = j_pk2 - i_sat
    j_end = min(st.size - 1, j_pk2 + max(n_win // 2, 5))
    out = dict(status="ok", i_first_peak=i_pk, step_first_peak=int(st[i_pk]), i_sat=i_sat, step_sat=int(st[i_sat]), e1_plateau=plateau, e1_at_sat=float(e1s[i_sat]),
               i_chi2_peak=j_pk2, step_chi2_peak=int(st[j_pk2]), chi2_peak_w2=float(S["w2"][j_pk2]), chi2_peak=float(S["chi2"][j_pk2]), peak_at_end=at_end,
               w2_at_sat=float(S["w2"][i_sat]), w2_at_first_peak=float(S["w2"][i_pk]), n_points=int(j_end - i_sat + 1), window_steps=[int(st[i_sat]), int(st[j_end])])
    sel = slice(i_sat, j_end + 1)
    s0 = S["sigma"][0]
    # the second mode's onset under the frozen first mode, evaluated at the saturation point (second_onset_pred)
    m1v = min(abs(S["m1"][i_sat]), 0.999); m1h = min(abs(S["m1h"][i_sat]), 0.999)
    out["w2_onset_pred"], out["rho_v_sat"], out["rho_h_sat"] = second_onset_pred(m1v, m1h); out["m1_at_sat"] = [m1v, m1h]
    for name, y in (("sigma", S["sigma"]), ("lin", S["lin"]), ("per_flip", S.get("per_flip"))):
        if y is None:
            continue
        f = NQ.two_segment_fit(S["w2"][sel], y[sel])
        if f:
            f["kink_minus_peak"] = f["breakpoint"] - out["chi2_peak_w2"]; f["kink_minus_onset"] = f["breakpoint"] - 1.0; f["kink_minus_onset_pred"] = f["breakpoint"] - out["w2_onset_pred"]
            f["slope_factor"] = f["slope_after"] / f["slope_before"] if f["slope_before"] != 0 else None
            if name == "sigma":
                f["slope_after_rel"] = f["slope_after"] / s0; f["slope_before_rel"] = f["slope_before"] / s0
                f1 = first.get("fit_sigma") or {}
                f["after_over_first_after"] = f["slope_after"] / f1["slope_after"] if f1.get("slope_after") else None
                f["same_sign"] = bool(f["slope_change"] < 0) if f1.get("slope_change", 0) < 0 else bool(f["slope_change"] > 0)
                f["after_more_negative"] = bool(f["slope_after"] < f["slope_before"])
        out[f"fit_{name}"] = f
    # the law through the two windows: k on e for lin / lin(0)
    lin = S["lin"] / S["lin"][0]
    dep1 = (row or {}).get("departures", {}).get("1")
    first_sel = st <= (dep1 if dep1 else st[i_pk])
    out["law"] = dict(k_first_window=T.fit_k(e[first_sel], lin[first_sel])["k"], k_second_window=T.fit_k(e[sel], lin[sel])["k"], k_all=T.fit_k(e, lin)["k"],
                      k_second_window_on_e2=T.fit_k(e2[sel], lin[sel])["k"], e1_range_second=[float(e1[i_sat]), float(e1[j_end])], e2_range_second=[float(e2[i_sat]), float(e2[j_end])])
    return out


def old_second(row):
    s = (row or {}).get("second") or {}
    f = s.get("fit_sigma") or {}
    return dict(chi2_peak_w=s.get("chi2_peak_w"), peak_at_end=s.get("peak_at_end"), kink_w=f.get("breakpoint"), kink_minus_peak=f.get("kink_minus_peak"), slope_before=f.get("slope_before"),
                slope_after=f.get("slope_after"), slope_factor=f.get("slope_factor"), z=f.get("z_change"))


def cmd_reader(a):
    ser = T.landed_series()
    rows = []
    for k, rec in ser.items():
        S = rec["S"]; nv, nh = rec["n_v"], rec["n_h"]; row = rec["row"]
        new = second_reader(S, nv, nh, row)
        rows.append(dict(id=k, n_v=nv, n_h=nh, ratio=nh / nv, main=rec["main"], seed=(row or {}).get("seed"), first=dict(kink_w=((row or {}).get("first", {}).get("fit_sigma") or {}).get("breakpoint"),
                         chi_peak_w=(row or {}).get("first", {}).get("chi_peak_w"), kink_minus_peak=(row or {}).get("first", {}).get("kink_minus_peak"),
                         slope_after_rel=(row or {}).get("first", {}).get("slope_after_rel"), slope_before_rel=(row or {}).get("first", {}).get("slope_before_rel"),
                         z=((row or {}).get("first", {}).get("fit_sigma") or {}).get("z_change")), old=old_second(row), new=new))
    groups = {}
    for r in rows:
        key = f"{r['n_v']}_{r['n_h']}_{'main' if r['main'] else 'task'}"
        groups.setdefault(key, []).append(r)
    summ = {}
    for key, rs in groups.items():
        ok = [r for r in rs if r["new"].get("status") == "ok" and r["new"].get("fit_sigma") and not r["new"].get("peak_at_end")]
        fs = [r["new"]["fit_sigma"] for r in ok]
        g = dict(n_v=rs[0]["n_v"], n_h=rs[0]["n_h"], ratio=rs[0]["ratio"], n=len(rs), n_ok=len(ok), n_peak_at_end=int(sum(1 for r in rs if r["new"].get("peak_at_end"))),
                 new=dict(kink_minus_peak=T.gstats([f["kink_minus_peak"] for f in fs]), kink_minus_onset=T.gstats([f["kink_minus_onset"] for f in fs]), kink_minus_onset_pred=T.gstats([f["kink_minus_onset_pred"] for f in fs]),
                          w2_onset_pred=T.gstats([r["new"]["w2_onset_pred"] for r in ok]), kink_w=T.gstats([f["breakpoint"] for f in fs]),
                          chi2_peak_w=T.gstats([r["new"]["chi2_peak_w2"] for r in ok]), slope_before_rel=T.gstats([f["slope_before_rel"] for f in fs]), slope_after_rel=T.gstats([f["slope_after_rel"] for f in fs]),
                          slope_factor=T.gstats([f.get("slope_factor") for f in fs]), z=T.gstats([f["z_change"] for f in fs]), n_significant=int(sum(1 for f in fs if abs(f["z_change"]) > 3)),
                          n_same_sign=int(sum(1 for f in fs if f.get("same_sign"))), n_after_more_negative=int(sum(1 for f in fs if f.get("after_more_negative"))),
                          after_over_first_after=T.gstats([f.get("after_over_first_after") for f in fs]), n_points=T.gstats([r["new"]["n_points"] for r in ok]),
                          w2_at_sat=T.gstats([r["new"]["w2_at_sat"] for r in ok]), w2_at_first_peak=T.gstats([r["new"]["w2_at_first_peak"] for r in ok]),
                          step_sat=T.gstats([r["new"]["step_sat"] for r in ok]), step_first_peak=T.gstats([r["new"]["step_first_peak"] for r in ok]),
                          k_first_window=T.gstats([r["new"]["law"]["k_first_window"] for r in ok]), k_second_window=T.gstats([r["new"]["law"]["k_second_window"] for r in ok]),
                          k_second_window_on_e2=T.gstats([r["new"]["law"]["k_second_window_on_e2"] for r in ok]),
                          lin_z=T.gstats([r["new"]["fit_lin"]["z_change"] for r in ok if r["new"].get("fit_lin")]), lin_kink_minus_peak=T.gstats([r["new"]["fit_lin"]["kink_minus_peak"] for r in ok if r["new"].get("fit_lin")]),
                          per_flip_z=T.gstats([r["new"]["fit_per_flip"]["z_change"] for r in ok if r["new"].get("fit_per_flip")]), per_flip_kink_minus_peak=T.gstats([r["new"]["fit_per_flip"]["kink_minus_peak"] for r in ok if r["new"].get("fit_per_flip")])),
                 old=dict(kink_minus_peak=T.gstats([r["old"]["kink_minus_peak"] for r in rs if not r["old"].get("peak_at_end")]), slope_factor=T.gstats([r["old"]["slope_factor"] for r in rs if not r["old"].get("peak_at_end")]),
                          z=T.gstats([r["old"]["z"] for r in rs if not r["old"].get("peak_at_end")]), n_significant=int(sum(1 for r in rs if r["old"].get("z") is not None and abs(r["old"]["z"]) > 3 and not r["old"].get("peak_at_end"))),
                          n_negative_change=int(sum(1 for r in rs if r["old"].get("slope_after") is not None and r["old"]["slope_after"] < r["old"]["slope_before"] and not r["old"].get("peak_at_end")))),
                 first=dict(kink_minus_peak=T.gstats([r["first"]["kink_minus_peak"] for r in rs]), slope_after_rel=T.gstats([r["first"]["slope_after_rel"] for r in rs]), slope_before_rel=T.gstats([r["first"]["slope_before_rel"] for r in rs]),
                            z=T.gstats([r["first"]["z"] for r in rs])))
        summ[key] = g
    T.jdump(dict(rows=rows, groups=summ, written=T.now(), sat_frac=SAT_FRAC), T.ROOT / "reader.json")
    for key, g in summ.items():
        n = g["new"]; o = g["old"]
        def m(x, fmt="{:.3f}"):
            return fmt.format(x["mean"]) if x else "-"
        print(f"{key:22s} n {g['n']} ok {g['n_ok']} | NEW kink-peak {m(n['kink_minus_peak'])} kink-1 {m(n['kink_minus_onset'])} kink-onset_pred {m(n['kink_minus_onset_pred'])} (pred {m(n['w2_onset_pred'])}) after/init {m(n['slope_after_rel'], '{:.2f}')} before {m(n['slope_before_rel'], '{:.2f}')} z {m(n['z'], '{:.0f}')} sig {n['n_significant']} neg {n['n_after_more_negative']} "
              f"after/first {m(n['after_over_first_after'], '{:.2f}')} k1 {m(n['k_first_window'], '{:.2f}')} k2 {m(n['k_second_window'], '{:.2f}')} pts {m(n['n_points'], '{:.0f}')} | OLD kink-peak {m(o['kink_minus_peak'])} z {m(o['z'], '{:.0f}')} sig {o['n_significant']} neg {o['n_negative_change']}")


# ---------------------------------------------------------------------------------------------------------------------
# analysis, tables, figures
# ---------------------------------------------------------------------------------------------------------------------
def enum_summary():
    out = {}
    for p in sorted((T.ROOT / "enum").glob("enum_*.json")):
        d = T.jload(p); rows = d["rows"]; off = d["n_v"] != d["n_h"]
        near = [r for r in rows if 0.9 <= r["c_over_onset"] <= 1.5]
        out[p.stem] = dict(n_v=d["n_v"], n_h=d["n_h"], seed=d["seed"], c_onset=d["c_onset"], identity_rel_err_max=max(r["identity_rel_err"] for r in rows) if off else None,
                           flips_identity_max=max(r["flips_identity_rel_err"] for r in rows), flips_meanfield_err_max=max(r["flips_meanfield_rel_err"] for r in rows),
                           mean_part_diff_at_onset=[r["mean_part_diff_over_Eord"] for r in rows if abs(r["c_over_onset"] - 1.0) < 1e-9][0],
                           mean_part_diff_deep=[r["mean_part_diff_over_Eord"] for r in rows if abs(r["c_over_onset"] - 2.0) < 1e-9][0],
                           Q_rise_max=max(r["Q_over_Q0"] for r in rows) if off else None,
                           formula_dev_full_e03=max([abs(r["Q_over_Q0"] - r["formula_full"]) for r in rows if r["e_excess"] <= 0.3] or [float("nan")]) if off else None,
                           formula_dev_full_deep=max([abs(r["Q_over_Q0"] - r["formula_full"]) for r in rows if r["e_excess"] > 0.3] or [float("nan")]) if off else None,
                           nl_over_sigma_max=max(abs(r["sigma_nl"] / r["sigma"]) for r in rows if r["sigma"] > 0),
                           rows=[dict(c_over_onset=r["c_over_onset"], weff=r["weff"], e_excess=r["e_excess"], Q=r["Q_over_Q0"], full=r["formula_full"], linear=r["formula_linear"], flips=r["flips_over_0"], flips_formula=r["flips_formula"],
                                      cross=r["cross_prob"], mean_diff=r["mean_part_diff_over_Eord"]) for r in rows])
    return out


def cmd_analyze(a):
    an = dict(written=T.now(), declared=T.jload(T.ROOT / "declared.json"))
    an["enum"] = enum_summary()
    an["static"] = T.static_summary() if (T.ROOT / "static").exists() else {}
    if (T.ROOT / "landed.json").exists():
        L = T.jload(T.ROOT / "landed.json"); an["landed"] = dict(groups=L["groups"], V0=L["V0"])
    if (T.ROOT / "reader.json").exists():
        an["reader"] = T.jload(T.ROOT / "reader.json")["groups"]
    if (T.ROOT / "br" / "br_analysis.json").exists():
        an["br"] = T.jload(T.ROOT / "br" / "br_analysis.json")["summary"]["groups"]
    T.jdump(an, T.ROOT / "analysis.json"); print("analysis", T.ROOT / "analysis.json")
    write_tables(an)


def f3(x, fmt="{:.3g}"):
    if x is None:
        return "-"
    if isinstance(x, dict):
        return fmt.format(x["mean"]) + (f" ({fmt.format(x['min'])} to {fmt.format(x['max'])})" if x.get("n", 1) > 1 else "")
    try:
        return fmt.format(x)
    except (TypeError, ValueError):
        return str(x)


def write_tables(an):
    L = ["# Tables of task clln-e4-rkm-dissip-theory", "", f"Written {an['written']}. Every number from the files named in each section.", ""]
    # Part 1 static
    L += ["## Part 1 b: the static check rows (`static/static_<nv>_<nh>_s<seed>.json`, the summary in `analysis.json` static)", "",
          "Per file: V0 per layer (the paramagnetic link-argument variance), P_v / P_h against r = sqrt(N_v / N_h), the paramagnetic flips over N / 2, and the maximum errors of the derivation's pieces over the scan: the two layers' mean parts (relative to E_ord, points with e > 0.02), V_L / V0 against 1 - m_O^2, Phi_L / P_L against the formula, Q / Q_0 against the full and the linear forms (e <= 0.4), the flips against 1 - f (k_f 1) and 1 - f / (1 - c_0).", "",
          "| shape | seed | V0_h | V0_v | P_v / P_h measured | r bare | r_eff | flips0 / (N/2) | mean parts | heat identity (abs / Q0) | var h vs 1 - m^2 | var v | var h vs 1 - q (e > 0.1) | var v | Phi h | Phi v | Phi h (measured V) | Phi v (measured V) | Q full (e <= 0.4) | Q full (e > 0.1) | Q full bare r (e > 0.1) | Q measured V | Q linear | flips k1 | flips kc |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in sorted(an.get("static", {}).items()):
        e = g["errors"]
        L.append(f"| ({g['n_v']}, {g['n_h']}) | {g['seed']} | {g['V0_h']:.3f} | {g['V0_v']:.3f} | {f3(g['P_v_over_P_h'])} | {g['r_bare']:.3f} | {g['r_eff']:.3f} | {g['flips0_over_halfN']:.3f} | {f3(e['mean_part_max_rel'])} | {f3(e.get('heat_identity_abs_max'))} | {f3(e['var_h_max'])} | {f3(e['var_v_max'])} | {f3(e.get('var_h_q_max'))} | {f3(e.get('var_v_q_max'))} | {f3(e['phi_h_max'])} | {f3(e['phi_v_max'])} | {f3(e.get('phi_h_measuredV_max'))} | {f3(e.get('phi_v_measuredV_max'))} | {f3(e['Q_full_max_e04'])} | {f3(e.get('Q_full_max_ordered'))} | {f3(e.get('Q_full_bare_r_max_ordered'))} | {f3(e.get('Q_measuredV_max'))} | {f3(e['Q_linear_max_e04'])} | {f3(e['flips_k1_max'])} | {f3(e['flips_kc_max'])} |")
    L += ["", "Per point of two files (the (400, 100) and (100, 1600) seed-0 scans): the measured against the predicted pieces.", "",
          "| shape | w_eff | m_v | m_h | m_h / m_v | e | mean_v / mean_h | q_v, q_h | V_h / V0, pred 1 - m_v^2, 1 - q_v | V_v / V0, pred 1 - m_h^2, 1 - q_h | Phi_h / P, pred, pred(measured V) | Phi_v / P, pred, pred(measured V) | Q / Q0, full, full(measured V), linear | flips, pred k1 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in ("static_400_100_s0", "static_100_1600_s0", "static_566_283_s0"):
        g = an.get("static", {}).get(key)
        if not g:
            continue
        for x in g["rows"]:
            L.append(f"| ({g['n_v']}, {g['n_h']}) | {x['weff']:.2f} | {x['m_v']:.3f} | {x['m_h']:.3f} | {f3(x['mh_over_mv'])} | {x['e']:.3f} | {x['mean_parts']['mean_v']:.3g} / {x['mean_parts']['mean_h']:.3g} | {x['var']['q_v']:.3f}, {x['var']['q_h']:.3f} | {x['var']['Vh_over_V0']:.3f}, {x['var']['pred_h']:.3f}, {x['var']['pred_h_q']:.3f} | {x['var']['Vv_over_V0']:.3f}, {x['var']['pred_v']:.3f}, {x['var']['pred_v_q']:.3f} | "
                     f"{x['phi']['h_over_P']:.3f}, {x['phi']['pred_h']:.3f}, {x['phi']['pred_h_measuredV']:.3f} | {x['phi']['v_over_P']:.3f}, {x['phi']['pred_v']:.3f}, {x['phi']['pred_v_measuredV']:.3f} | {f3(x['Q_over_Q0']['measured'])}, {f3(x['Q_over_Q0']['full'])}, {f3(x['Q_over_Q0']['full_measuredV'])}, {f3(x['Q_over_Q0']['linear'])} | {x['flips']['ratio']:.3f}, {x['flips']['pred_k1']:.3f} |")
    # Part 1 landed
    if "landed" in an:
        L += ["", "## Part 1 c: the landed series against the formula (`landed.json`)", "",
              "k_lin: the scout's whole-row fit of sigma_lin / sigma_lin(0) against e = m_v1 m_h1 + m_v2 m_h2 on the recorded series (rec), on the full form evaluated on the same (m_v, m_h) series (full) and on the first-order form (linear); the onset prediction alpha (s + 1/s); the rms of the full and the linear forms against the recorded series (whole row and e <= 0.25); the flips' k on f and c_0; the per-flip k on e recorded, from the full form with k_f 1 and with k_f = 1 / (1 - c_0); the slaving ratio m_h / m_v predicted, at the first peak and at the end.", "",
              "| (N_v, N_h) | rows | n | r_eff | k_lin rec | k_lin full | k_lin full + crit | k_lin linear | k onset pred (bare r) | k onset pred (r_eff) | rms full | rms full + crit | rms linear | rms 1 - 2e | rms full e<=0.25 | rms linear e<=0.25 | chi_within max | flips k_f | c_0 | per-flip k rec | per-flip k full (k_f 1) | per-flip k full (k_f c) | per-flip k leading | slaving pred | at peak | at end | e_max |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in an["landed"]["groups"].items():
            L.append(f"| ({g['n_v']}, {g['n_h']}) | {'main' if g['main'] else 'task'} | {len(g['ids'])} | {f3(g.get('r_eff'))} | {f3(g['k_lin_recorded'])} | {f3(g.get('k_lin_full'))} | {f3(g.get('k_lin_full_crit'))} | {f3(g.get('k_lin_linear'))} | {f3(g.get('k_onset_pred'))} | {f3(g.get('k_onset_pred_reff'))} | {f3(g.get('rms_full'))} | {f3(g.get('rms_full_crit'))} | {f3(g.get('rms_linear'))} | {f3(g.get('rms_1m2e'))} | {f3(g.get('rms_full_e0.25'))} | {f3(g.get('rms_linear_e0.25'))} | {f3(g.get('chi_within_max'))} | "
                     f"{f3(g.get('flips_k_recorded'))} | {f3(g.get('flips_c0'))} | {f3(g.get('pf_k_recorded'))} | {f3(g.get('pf_k_full_k1'))} | {f3(g.get('pf_k_full_kc'))} | {f3(g.get('pf_k_leading_pred'))} | {f3(g.get('slaving_pred'))} | {f3(g.get('slaving_at_peak'))} | {f3(g.get('slaving_at_end'))} | {f3(g.get('e_max'))} |")
    # Part 1 enum
    L += ["", "## Part 1 a: the exact enumerable chains (`enum/enum_<nv>_<nh>_s<seed>.json`; the matched uniform-gain probit chain, amendment 1)", "",
          "| (N_v, N_h) | seed | c_onset | identity sigma_lin = (beta_v - beta_h) Q, max rel err | flips posterior identity, max rel err | flips mean-field form, max rel err | mean parts' difference / E_ord at the onset, at 2x | max Q / Q0 (the finite-size rise) | max dev of the full form, e_x <= 0.3 | deep | max nl / sigma |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in an["enum"].items():
        L.append(f"| ({g['n_v']}, {g['n_h']}) | {g['seed']} | {g['c_onset']:.2f} | {f3(g['identity_rel_err_max'], '{:.1e}')} | {f3(g['flips_identity_max'], '{:.1e}')} | {f3(g['flips_meanfield_err_max'])} | {f3(g['mean_part_diff_at_onset'])}, {f3(g['mean_part_diff_deep'])} | {f3(g['Q_rise_max'])} | {f3(g['formula_dev_full_e03'])} | {f3(g['formula_dev_full_deep'])} | {f3(g['nl_over_sigma_max'])} |")
    # Part 3
    if "reader" in an:
        L += ["", "## Part 3: the second-transition reader, old against new (`reader.json`)", "",
              "First: the landed first-break numbers (the kink against the first chi peak, the slopes before and after relative to sigma_init, z). OLD: the dissipation scout's second window (from the first chi peak). NEW: the window from the first mode's saturation (e_1 within 5 percent of its plateau). kink - peak: the breakpoint against the chi_u2 peak; kink - 1: against the u2 onset; after / first: the second after-slope over the first after-slope; k1, k2: the law's k on e in the first window (to the mode-1 departure) and in the second window; sig: rows with |z| > 3; neg: rows whose after-slope is more negative than the before-slope (a fall that steepens).", "",
              "| (N_v, N_h) | rows | n | n ok | first: kink - peak | after | before | z | OLD: kink - peak | factor | z | sig | neg | NEW: kink - peak | kink - 1 | kink - predicted onset | predicted onset | after | before | factor | z | sig | neg | after / first | k1 | k2 | k2 on e2 | points | w2 at sat | w2 at first peak | step sat | step first peak |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in an["reader"].items():
            n = g["new"]; o = g["old"]; f = g["first"]
            L.append(f"| ({g['n_v']}, {g['n_h']}) | {key.split('_')[-1]} | {g['n']} | {g['n_ok']} | {f3(f['kink_minus_peak'])} | {f3(f['slope_after_rel'])} | {f3(f['slope_before_rel'])} | {f3(f['z'], '{:.0f}')} | {f3(o['kink_minus_peak'])} | {f3(o['slope_factor'])} | {f3(o['z'], '{:.0f}')} | {o['n_significant']} | {o['n_negative_change']} | "
                     f"{f3(n['kink_minus_peak'])} | {f3(n['kink_minus_onset'])} | {f3(n['kink_minus_onset_pred'])} | {f3(n['w2_onset_pred'])} | {f3(n['slope_after_rel'])} | {f3(n['slope_before_rel'])} | {f3(n['slope_factor'])} | {f3(n['z'], '{:.0f}')} | {n['n_significant']} | {n['n_after_more_negative']} | {f3(n['after_over_first_after'])} | {f3(n['k_first_window'])} | {f3(n['k_second_window'])} | {f3(n['k_second_window_on_e2'])} | {f3(n['n_points'], '{:.0f}')} | {f3(n['w2_at_sat'])} | {f3(n['w2_at_first_peak'])} | {f3(n['step_sat'], '{:.0f}')} | {f3(n['step_first_peak'], '{:.0f}')} |")
    # Part 2
    if "br" in an:
        L += ["", "## Part 2: Baiesi and Rosso's model, free against tied (`br/runs/br_<D>_<L>_<arm>_s<seed>.json`, `br/br_analysis.json`; LITERATURE CONTROL)", "",
              "sigma_BR: their eq. 29 on the small layer's composed chain per double step (init, maximum, end, the change over the second half of training, rows rising); sigma: the full alternating chain's entropy production per sweep (end over init, the change over the second half, rows falling, the law's k on e); per flip likewise; flips' k on f; e and f at the end; the exact log-likelihood per data point at the init and the end.", "",
              "| (D, L) | arm | n | detailed balance | sigma_BR init | max | end | null end (smoothed) | end / null | ratio rising 2nd half | sigma (full chain) init / null | end / null | 2nd-half change of sigma | ratio falling 2nd half | k on e (ratio) | per flip end / null | k on e (ratio) | falling | flips k_f | e end | f end | 2e - f | loglik init | end | self-transition end | tau end |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in an["br"].items():
            L.append(f"| ({g['D']}, {g['L']}) | {g['arm']} | {g['n']} | {g.get('n_detailed_balance', 0)} | {f3(g['sigma_BR_init'])} | {f3(g['sigma_BR_max'])} | {f3(g['sigma_BR_end'])} | {f3(g['sigma_BR_null_end'])} | {f3(g['sigma_BR_end_over_null'])} | {g['n_BR_ratio_rising_second_half']} | {f3(g['sigma_ratio_to_null_init'])} | {f3(g['sigma_ratio_to_null_end'])} | {f3(g.get('sigma_second_half_change'))} | {g['n_sigma_ratio_falling_second_half']} | {f3(g['sigma_k_on_e_ratio'])} | "
                     f"{f3(g['per_flip_ratio_to_null_end'])} | {f3(g['per_flip_k_on_e_ratio'])} | {g['n_per_flip_ratio_falling_second_half']} | {f3(g['flips_k_on_f'])} | {f3(g['e_end'])} | {f3(g['f_end'])} | {f3(g['two_e_minus_f_end'])} | {f3(g['loglik_init'])} | {f3(g['loglik_end'])} | {f3(g['self_transition_end'])} | {f3(g['tau_end'])} |")
    (T.ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("tables", T.ROOT / "tables.md")


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = T.ROOT / "figures"; fig_dir.mkdir(exist_ok=True)
    # figure 1: the static check: Q / Q0 against e with the full and linear forms, per shape; Phi per layer; flips
    st = T.static_summary()
    shapes = sorted({(g["n_v"], g["n_h"]) for g in st.values() if g["n_v"] != g["n_h"]}, key=lambda s: s[1] / s[0])
    if shapes:
        fig, axes = plt.subplots(2, len(shapes), figsize=(3.2 * len(shapes), 6), squeeze=False)
        for j, (nv, nh) in enumerate(shapes):
            for key, g in st.items():
                if (g["n_v"], g["n_h"]) != (nv, nh):
                    continue
                e = [x["e"] for x in g["rows"]]
                ax = axes[0, j]; ax.plot(e, [x["Q_over_Q0"]["measured"] for x in g["rows"]], "ko", ms=4, label="measured" if g["seed"] == 0 else None)
                ax.plot(e, [x["Q_over_Q0"]["full"] for x in g["rows"]], "r-", lw=1, label="full form" if g["seed"] == 0 else None)
                ax.plot(e, [x["Q_over_Q0"]["linear"] for x in g["rows"]], "b--", lw=1, label="first order" if g["seed"] == 0 else None)
                ax.plot(e, [1 - 2 * x for x in e], "k:", lw=0.8, label="1 - 2e" if g["seed"] == 0 else None)
                ax.set_title(f"({nv}, {nh})", fontsize=9); ax.set_xlabel("e = m_v m_h"); ax.set_ylim(-0.1, 1.3)
                if j == 0:
                    ax.set_ylabel("Q / Q0 (= sigma_lin / sigma_lin(0))"); ax.legend(fontsize=7)
                ax = axes[1, j]
                ax.plot(e, [x["phi"]["h_over_P"] for x in g["rows"]], "o", color="C0", ms=3, label="Phi_h / P_h" if g["seed"] == 0 else None); ax.plot(e, [x["phi"]["pred_h"] for x in g["rows"]], "-", color="C0", lw=1)
                ax.plot(e, [x["phi"]["v_over_P"] for x in g["rows"]], "s", color="C1", ms=3, label="Phi_v / P_v" if g["seed"] == 0 else None); ax.plot(e, [x["phi"]["pred_v"] for x in g["rows"]], "-", color="C1", lw=1)
                ax.plot(e, [x["flips"]["ratio"] for x in g["rows"]], "^", color="C2", ms=3, label="flips / flips0" if g["seed"] == 0 else None); ax.plot(e, [x["flips"]["pred_k1"] for x in g["rows"]], "-", color="C2", lw=1)
                ax.plot(e, [x["var"]["Vh_over_V0"] for x in g["rows"]], "x", color="C3", ms=3, label="V_h / V0" if g["seed"] == 0 else None); ax.plot(e, [x["var"]["pred_h"] for x in g["rows"]], "-", color="C3", lw=0.8)
                ax.set_xlabel("e"); ax.set_ylim(-0.05, 1.1)
                if j == 0:
                    ax.set_ylabel("pieces (points) and formulas (lines)"); ax.legend(fontsize=7)
        fig.suptitle("Part 1 b: the static planted check rows (circuit, 128 chains): the heat law and its pieces", fontsize=10); fig.tight_layout(); fig.savefig(fig_dir / "part1_static.png", dpi=130); plt.close(fig)
    # figure 2: the landed series against the formula
    if (T.ROOT / "landed.json").exists():
        Ld = T.jload(T.ROOT / "landed.json")
        rows = [r for r in Ld["rows"] if not r["main"] and r["n_v"] != r["n_h"]]
        shp = sorted({(r["n_v"], r["n_h"]) for r in rows}, key=lambda s: s[1] / s[0])
        fig, axes = plt.subplots(2, len(shp), figsize=(3.0 * len(shp), 6), squeeze=False)
        for j, (nv, nh) in enumerate(shp):
            for r in rows:
                if (r["n_v"], r["n_h"]) != (nv, nh):
                    continue
                s = Ld["series"][r["id"]]; e = np.array(s["e"])
                ax = axes[0, j]; ax.plot(e, s["lin"], ".", color="k", ms=2, alpha=0.5); ax.plot(e, s["full"], "-", color="r", lw=0.8, alpha=0.7); ax.plot(e, s["linear"], "--", color="b", lw=0.6, alpha=0.6)
                ax = axes[1, j]; ax.plot(e, np.array(s["lin"]) - np.array(s["full"]), ".", color="r", ms=2, alpha=0.5); ax.plot(e, np.array(s["lin"]) - np.array(s["linear"]), ".", color="b", ms=2, alpha=0.4)
            axes[0, j].plot([0, 0.45], [1, 1 - 0.9], "k:", lw=0.8); axes[0, j].set_title(f"({nv}, {nh})", fontsize=9); axes[0, j].set_xlabel("e"); axes[1, j].set_xlabel("e"); axes[1, j].axhline(0, color="k", lw=0.5)
            axes[1, j].set_ylim(-0.15, 0.15)
        axes[0, 0].set_ylabel("sigma_lin / init: recorded (dots), full form (red), first order (blue), 1 - 2e (dotted)"); axes[1, 0].set_ylabel("recorded minus form (red full, blue first order)")
        fig.suptitle("Part 1 c: the landed training rows against the formula evaluated on their own (m_v, m_h) series", fontsize=10); fig.tight_layout(); fig.savefig(fig_dir / "part1_landed.png", dpi=130); plt.close(fig)
    # figure 3: Part 2
    if (T.ROOT / "br" / "br_analysis.json").exists():
        B = T.jload(T.ROOT / "br" / "br_analysis.json")["summary"]
        shp = sorted({(r["D"], r["L"]) for r in B["rows"].values()})
        fig, axes = plt.subplots(3, len(shp), figsize=(3.4 * len(shp), 8), squeeze=False)
        for j, (D, L_) in enumerate(shp):
            for rid, r in B["rows"].items():
                if (r["D"], r["L"]) != (D, L_):
                    continue
                s = B["series"][rid]; col = "C3" if r["arm"] == "free" else "C0"; lab = r["arm"] if r["seed"] == 0 else None
                axes[0, j].plot(s["step_BR"], s["sigma_BR"], "-", color=col, lw=1, label=lab); axes[0, j].plot(s["step_BR"], s["sigma_BR_null_smoothed"], ":", color=col, lw=0.8)
                axes[1, j].plot(s["step"], s["ratio"], "-", color=col, lw=1, label=lab)
                axes[2, j].plot(s["e"], s["ratio_pf"], ".", color=col, ms=2, label=lab)
            ee = np.linspace(0, 0.4, 20); axes[2, j].plot(ee, 1 - 2 * ee, "k:", lw=0.8)
            axes[0, j].set_title(f"(D, L) = ({D}, {L_})", fontsize=9); axes[0, j].set_xlabel("update"); axes[1, j].set_xlabel("update"); axes[2, j].set_xlabel("e = sum m_v m_h")
        axes[0, 0].set_ylabel("sigma_BR (their eq. 29, small layer); dotted: the null"); axes[1, 0].set_ylabel("full chain sigma / its same-scale null"); axes[2, 0].set_ylabel("sigma per flip / null; dotted 1 - 2e"); axes[0, 0].legend(fontsize=8)
        for j in range(len(shp)):
            axes[0, j].set_yscale("symlog", linthresh=1e-3); axes[1, j].set_yscale("log")
        fig.suptitle("Part 2: Baiesi and Rosso's model (free, red) against the two-temperature tie (blue); literature control", fontsize=10); fig.tight_layout(); fig.savefig(fig_dir / "part2_br.png", dpi=130); plt.close(fig)
    # figure 4: Part 3, one row per shape: sigma against w2 with the old and new windows
    if (T.ROOT / "reader.json").exists():
        R = T.jload(T.ROOT / "reader.json"); ser = T.landed_series()
        rows = [r for r in R["rows"] if not r["main"] and r["n_v"] != r["n_h"] and r["new"].get("status") == "ok" and r["seed"] == 0]
        rows += [r for r in R["rows"] if r["main"] and r["n_v"] != r["n_h"] and r["n_v"] + r["n_h"] > 1000 and r["new"].get("status") == "ok" and r["seed"] == 0]
        if rows:
            fig, axes = plt.subplots(1, len(rows), figsize=(3.0 * len(rows), 3.6), squeeze=False)
            for j, r in enumerate(rows):
                S = ser[r["id"]]["S"]; n = r["new"]; ax = axes[0, j]
                ax.plot(S["w2"], S["sigma"] / S["sigma"][0], ".", color="k", ms=2)
                ax.axvspan(S["w2"][n["i_first_peak"]], S["w2"][n["i_chi2_peak"]], color="C1", alpha=0.12, label="old window start (first chi peak)")
                ax.axvspan(S["w2"][n["i_sat"]], S["w2"][min(len(S["w2"]) - 1, n["i_sat"] + n["n_points"] - 1)], color="C0", alpha=0.18, label="new window (from mode-1 saturation)")
                ax.axvline(n["chi2_peak_w2"], color="C2", lw=1, ls=":", label="chi_u2 peak")
                if n.get("fit_sigma"):
                    ax.axvline(n["fit_sigma"]["breakpoint"], color="C0", lw=1, label="new break")
                if r["old"].get("kink_w") is not None:
                    ax.axvline(r["old"]["kink_w"], color="C1", lw=1, ls="--", label="old break")
                ax.set_title(f"({r['n_v']}, {r['n_h']}) s{r['seed']}", fontsize=9); ax.set_xlabel("w_eff along u2")
                if j == 0:
                    ax.set_ylabel("sigma / sigma_init"); ax.legend(fontsize=6)
            fig.suptitle("Part 3: the second-transition windows, old (orange) and new (blue), seed 0 per shape", fontsize=10); fig.tight_layout(); fig.savefig(fig_dir / "part3_reader.png", dpi=130); plt.close(fig)
    print("figures", fig_dir)


def add_parsers(sub):
    s = sub.add_parser("reader"); s.set_defaults(fn=cmd_reader)
    s = sub.add_parser("analyze"); s.set_defaults(fn=cmd_analyze)
    s = sub.add_parser("figures"); s.set_defaults(fn=cmd_figures)
