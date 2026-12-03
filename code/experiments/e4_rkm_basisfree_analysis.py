"""Task clln-e4-rkm-basisfree: the analysis of the two readers' records (results/e4_rkm_basisfree/part1/*.json, part2/*.json): the per-row and per-shape
tables, the declared clauses read, the figures. `analyze` writes analysis.json and tables.md, `figures` the PNGs under figures/."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments import e4_rkm_basisfree as F

jload, jdump = F.jload, F.jdump
KINDS = ("init", "first_peak", "dep2", "kink2", "chi2_peak", "end")


def _stats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return dict(n=0)
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, min=float(v.min()), max=float(v.max()))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------
def part1_rows():
    out = {}
    for p in sorted((F.ROOT / "part1").glob("*.json")):
        if p.name == "part1.json":
            continue
        r = jload(p); tk = r["target_kinds"]; tk["init"] = 0
        row = dict(id=r["id"], shape=r["shape"], seed=r["seed"], n_v=r["n_v"], nh=r["nh"], steps=r["steps"], seconds=r["seconds"], kink2_w=r.get("kink2_w"), kink2_z=r.get("kink2_z"), kink2_status=r.get("kink2_status"),
                   steps_at=dict(tk), per_target={})
        ident = r["training_identity"]
        row["identity_max"] = max(max(abs(v["sigma_landed"] - v["sigma_replay"]) / max(abs(v["sigma_landed"]), 1e-300), abs(v["sv1_landed"] - v["sv1_replay"]) / max(v["sv1_landed"], 1e-300),
                                      abs(v["chi1_landed"] - v["chi1_replay"]) / max(abs(v["chi1_landed"]), 1e-300), abs(v["m_pl_landed"] - v["m_pl_replay"]) / max(abs(v["m_pl_landed"]), 1e-300),
                                      abs(v["weff2_landed"] - v["weff2_replay"]) / max(v["weff2_landed"], 1e-300)) for v in ident.values())
        row["node_identity_max"] = max(max(abs(s["identity"]["sigma_lin_raw_diff"]), abs(s["identity"]["flips_diff"])) for s in r["summaries"].values())
        for kind in KINDS:
            st = tk.get(kind)
            if st is None or str(st) not in r["summaries"]:
                continue
            s = r["summaries"][str(st)]; bf = s["basis_free"]; pl = s["planted"]; gp = s["gains_planted"]; gw = s["gains"]
            sv = bf["cvh_sv"]
            m2 = s["recorded"]["mabs_u2"] * math.sqrt(r["n_v"]); m2h = s["recorded"]["mabsh_u2"] * math.sqrt(r["nh"])
            m1 = s["recorded"]["mabs_u1"] * math.sqrt(r["n_v"]); m1h = s["recorded"]["mabsh_u1"] * math.sqrt(r["nh"])
            row["per_target"][kind] = dict(step=int(st), n_modes=bf["n_modes_cvh"], sv1=sv[0], sv2=sv[1], sv3=sv[2] if len(sv) > 2 else None, sv3_over_sv2=bf.get("cvh_sv3_over_sv2"),
                                           ov1_xi0=bf["overlap_cvh_vs_planted"][0][0], ov2_xi1=bf["overlap_cvh_vs_planted"][1][1], ov2_xi0=bf["overlap_cvh_vs_planted"][1][0], ov3_xi2=bf["overlap_cvh_vs_planted"][2][2],
                                           ov1_u1=bf["overlap_cvh_vs_U"][0][0], ov2_u2=bf["overlap_cvh_vs_U"][1][1],
                                           e1_W=s["e_pairs"][0], e2_W=s["e_pairs"][1], e1_pl=pl["e_planted"][0], e2_pl=pl["e_planted"][1], e3_pl=pl["e_planted"][2], mv2_pl=pl["mv_planted"][1], mh2_pl=pl["mh_planted"][1],
                                           e1_landed=m1 * m1h, e2_landed=m2 * m2h, u2_vs_xi1=pl["overlap_U_vs_planted"][1][1], u1_vs_xi0=pl["overlap_U_vs_planted"][0][0], u2_vs_xi0=pl["overlap_U_vs_planted"][1][0],
                                           G_xi1=gp["ord"][1], G_xi0=gp["ord"][0], G_xi2=gp["ord"][2], weff_xi1=gp["weff"][1], G_u2=gw["ord"][1], G_u1=gw["ord"][0], weff_u2=gw["weff"][1], G_top_orth_u1=gw["ord_top_orth_u1"],
                                           q_v=s["q_v"], q_h=s["q_h"], var_over_V0_h=s["var_h_mean"] / s["V0_h_mean"], var_over_V0_v=s["var_v_mean"] / s["V0_v_mean"], chi_u2_landed=s["recorded"]["chi_u2"], Q_over_Q0=s["Q_over_Q0"])
        out[r["id"]] = row
    return out


def mnist_end_sv2():
    """The landed MNIST rows' second basis-free singular value at the end and at the second pair's departure (results/e4_rkm_mnist_law_2/part1/part1.json)."""
    p = F.LAW2 / "part1" / "part1.json"
    if not p.exists():
        return dict(end=[], dep2=[])
    t = jload(p)["table"]
    end = [r["node_end"]["cvh_sv"][1] for r in t if r.get("node_end") and r["node_end"].get("cvh_sv")]
    dep = [r["dep2"]["cvh_sv"][1] for r in t if r.get("dep2") and r["dep2"].get("cvh_sv")]
    return dict(end=end, dep2=dep, end_max=max(end) if end else None, dep2_max=max(dep) if dep else None)


def part1_clauses(rows, mn):
    n = len(rows)
    def at(kind, key):
        return [r["per_target"][kind][key] if kind in r["per_target"] else None for r in rows.values()]
    def count(cond, kind_needed=None):
        c = 0; tot = 0
        for r in rows.values():
            if kind_needed and kind_needed not in r["per_target"]:
                continue
            tot += 1
            try:
                if cond(r):
                    c += 1
            except (KeyError, TypeError):
                pass
        return c, tot
    cl = {}
    cl["P1a_identity"] = dict(max_training_identity=max(r["identity_max"] for r in rows.values()), max_node_identity=max(r["node_identity_max"] for r in rows.values()),
                              met=bool(max(r["identity_max"] for r in rows.values()) < 1e-9 and max(r["node_identity_max"] for r in rows.values()) < 1e-12), declared="1e-9 relative, 1e-12 absolute")
    c, t = count(lambda r: r["per_target"]["first_peak"]["sv2"] < F.E_ON, "first_peak")
    cl["P1b_first_peak"] = dict(rows_sv2_under_E_ON=c, of=t, met=bool(c == t), max_n_modes=max(at("first_peak", "n_modes") or [0]), sv2=_stats(at("first_peak", "sv2")), sv1=_stats(at("first_peak", "sv1")), declared="sv2 under 0.02 on 30 of 30")
    c, t = count(lambda r: r["per_target"]["kink2"]["n_modes"] == 2, "kink2")
    c2, _ = count(lambda r: r["per_target"]["kink2"]["n_modes"] == 2 and r["per_target"]["kink2"]["ov2_xi1"] > 0.8, "kink2")
    cl["P1c_second_kink_declared"] = dict(rows_count_2=c, rows_count_2_and_on_xi1=c2, of=t, met=bool(c2 >= 27), n_modes=_stats(at("kink2", "n_modes")), sv2=_stats(at("kink2", "sv2")), declared="count 2 with the vector on xi_1 on at least 27 of 30")
    c, t = count(lambda r: r["per_target"]["kink2"]["sv2"] > 5 * r["per_target"]["first_peak"]["sv2"] and r["per_target"]["kink2"]["sv2"] > 10 * r["per_target"]["kink2"]["sv3"] and r["per_target"]["kink2"]["ov2_xi1"] > 0.8, "kink2")
    cl["P1c_prime_onset"] = dict(rows=c, of=t, met=bool(c >= 27), sv2_kink_over_first_peak=_stats([r["per_target"]["kink2"]["sv2"] / max(r["per_target"]["first_peak"]["sv2"], 1e-12) for r in rows.values() if "kink2" in r["per_target"] and "first_peak" in r["per_target"]]),
                                 sv2_over_sv3_at_kink=_stats([r["per_target"]["kink2"]["sv2"] / max(r["per_target"]["kink2"]["sv3"], 1e-12) for r in rows.values() if "kink2" in r["per_target"]]),
                                 ov2_xi1_at_kink=_stats(at("kink2", "ov2_xi1")), ov2_xi1_at_first_peak=_stats(at("first_peak", "ov2_xi1")), declared="sv2 at the kink above 5x its first-peak value and 10x sv3, the vector on xi_1 above 0.8, on at least 27 of 30")
    c, t = count(lambda r: r["per_target"]["end"]["n_modes"] in (2, 3), "end")
    cl["P1d_end"] = dict(rows=c, of=t, met=bool(c == t), n_modes=_stats(at("end", "n_modes")), sv2=_stats(at("end", "sv2")), sv3=_stats(at("end", "sv3")), declared="2 or 3 on every row, never 1")
    def within30(r, kind):
        s2 = r["per_target"][kind]["sv2"]; e2 = abs(r["per_target"][kind]["e2_W"])
        return abs(e2 - s2) <= 0.3 * s2
    c, t = count(lambda r: within30(r, "kink2") and within30(r, "end"), "kink2")
    ck, _ = count(lambda r: within30(r, "kink2"), "kink2"); ce, te = count(lambda r: within30(r, "end"), "end")
    cl["P1e_two_readings"] = dict(rows_both=c, rows_kink=ck, rows_end=ce, of=t, met=bool(c >= 27), e2_W_over_sv2_at_kink=_stats([abs(r["per_target"]["kink2"]["e2_W"]) / max(r["per_target"]["kink2"]["sv2"], 1e-12) for r in rows.values() if "kink2" in r["per_target"]]),
                                  e2_W_over_sv2_at_end=_stats([abs(r["per_target"]["end"]["e2_W"]) / max(r["per_target"]["end"]["sv2"], 1e-12) for r in rows.values() if "end" in r["per_target"]]),
                                  e2_planted_over_sv2_at_end=_stats([abs(r["per_target"]["end"]["e2_pl"]) / max(r["per_target"]["end"]["sv2"], 1e-12) for r in rows.values() if "end" in r["per_target"]]),
                                  u2_vs_xi1_at_end=_stats(at("end", "u2_vs_xi1")), u2_vs_xi1_at_kink=_stats(at("kink2", "u2_vs_xi1")), declared="|e_2 on W's pair| within 30 percent of sv2 at the kink and the end on at least 27 of 30")
    c1, t1 = count(lambda r: 0.6 <= r["per_target"]["first_peak"]["G_xi1"] <= 0.97, "first_peak")
    c2, t2 = count(lambda r: 0.85 <= r["per_target"]["kink2"]["G_xi1"] <= 1.05, "kink2")
    c3, t3 = count(lambda r: r["per_target"]["end"]["G_xi1"] < r["per_target"]["kink2"]["G_xi1"], "kink2")
    cl["P1f_gain"] = dict(first_peak_in_band=c1, of_first=t1, kink_in_band=c2, of_kink=t2, end_below_kink=c3, of_end=t3, met=bool(c1 == t1 and c2 >= 24 and c3 == t3),
                          G_xi1_first_peak=_stats(at("first_peak", "G_xi1")), G_xi1_kink=_stats(at("kink2", "G_xi1")), G_xi1_chi2_peak=_stats(at("chi2_peak", "G_xi1")), G_xi1_end=_stats(at("end", "G_xi1")),
                          G_u2_kink=_stats(at("kink2", "G_u2")), G_xi0_first_peak=_stats(at("first_peak", "G_xi0")), G_xi0_end=_stats(at("end", "G_xi0")), declared="0.6 to 0.97 at the first peak on every row; 0.85 to 1.05 at the kink on at least 24; below the kink value at the end on every row")
    c, t = count(lambda r: r["steps_at"]["dep2"] < r["steps_at"]["kink2"], "kink2")
    c2, t2 = count(lambda r: r["per_target"]["dep2"]["n_modes"] == 2, "dep2")
    cl["P1g_dep2"] = dict(dep2_before_kink=c, of=t, count_2_at_dep2=c2, of_dep2=t2, met=bool(c == t and c2 >= 20), sv2_at_dep2=_stats(at("dep2", "sv2")), e2_landed_at_dep2=_stats(at("dep2", "e2_landed")), declared="the departure precedes the kink on every row and the count there is 2 on at least 20")
    mx = mn.get("end_max")
    c, t = count(lambda r: mx is not None and r["per_target"]["end"]["sv2"] > 5 * mx, "end")
    cl["P1h_contrast_with_mnist"] = dict(rows=c, of=t, met=bool(mx is not None and c == t), mnist_end_sv2_max=mx, mnist_dep2_sv2_max=mn.get("dep2_max"), planted_end_sv2=_stats(at("end", "sv2")), planted_kink_sv2=_stats(at("kink2", "sv2")),
                                         declared="the planted rows' end sv2 above 5x every MNIST landed row's end sv2 on 30 of 30")
    return cl


def part1_groups(rows):
    g = {}
    for r in rows.values():
        g.setdefault(r["shape"], []).append(r)
    out = {}
    for shape, rs in g.items():
        d = dict(shape=shape, n_v=rs[0]["n_v"], nh=rs[0]["nh"], n=len(rs), seeds=[r["seed"] for r in rs])
        for kind in KINDS:
            have = [r for r in rs if kind in r["per_target"]]
            if not have:
                continue
            d[kind] = {key: _stats([r["per_target"][kind][key] for r in have]) for key in ("n_modes", "sv1", "sv2", "sv3", "ov1_xi0", "ov2_xi1", "e2_W", "e2_pl", "e2_landed", "G_xi1", "G_u2", "G_xi0", "weff_xi1", "u2_vs_xi1", "q_v", "q_h", "chi_u2_landed")}
            d[kind]["steps"] = _stats([r["per_target"][kind]["step"] for r in have])
        out[shape] = d
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------
def part2_rows():
    out = {}
    for p in sorted((F.ROOT / "part2").glob("*.json")):
        r = jload(p); E = r["exact"]; A = r["predA"]; B = r["predB"]; M = r["measured"]; L = r["landed_measured"]
        K = len(E["lam2_top"])
        # (B2) the single-direction reading: every tracked pair's variance from its own quadratic-form gain, chi_k = c0_k / (1 - G_k^2), the bulk at its baseline
        G = np.array(B["G_quadratic_top"][:K]); c0v = np.array(E["c0_v_top"]); c0h = np.array(E["c0_h_top"]); lam2 = np.array(E["lam2_top"]); wh = np.array(E["w_h_top"]); wv = np.array(E["w_v_top"])
        den = np.maximum(1 - G ** 2, 0.05)
        chi_b2_v = c0v / den; chi_b2_h = c0h / den
        varB2_h = E["sf_h"] + float((lam2 * wh * (chi_b2_v - c0v)).sum()); varB2_v = E["sf_v"] + float((lam2 * wv * (chi_b2_h - c0h)).sum())
        row = dict(id=r["id"], n_v=r["n_v"], nh=r["nh"], seed=r["seed"], dataset=r["dataset"], diagonal=bool(r["n_v"] == r["nh"]), chains=r["chains"], sweeps=r["sweeps"],
                   identity=dict(sv1=abs(r["identity"]["sv1_recorded"] - r["identity"]["sv1_snapshot"]) / r["identity"]["sv1_recorded"], weff1=abs(r["identity"]["weff1_recorded"] - r["identity"]["weff1_snapshot"]) / r["identity"]["weff1_recorded"],
                                 gain_h=abs(r["identity"]["gain_h_recorded"] - r["identity"]["gain_h_snapshot"]) / r["identity"]["gain_h_recorded"]),
                   meas_h=M["var_over_V0_h"], meas_v=M["var_over_V0_v"], landed_h=L.get("var_over_V0_h"), landed_v=L.get("var_over_V0_v"),
                   A_h=A["var_over_V0_h"], A_v=A["var_over_V0_v"], A_ratio_h=A["ratio_to_measured_h"], A_ratio_v=A["ratio_to_measured_v"], A_ratio_landed_h=A.get("ratio_to_landed_h"), A_ratio_landed_v=A.get("ratio_to_landed_v"),
                   B_h=B["var_over_V0_h"], B_v=B["var_over_V0_v"], B_ratio_h=B["ratio_to_measured_h"], B_ratio_v=B["ratio_to_measured_v"], B_q_h=B["var_over_V0_h_qnoise"], B_q_v=B["var_over_V0_v_qnoise"], rho_A=B["rho_A"],
                   B2_h=varB2_h / M["V0_h"], B2_v=varB2_v / M["V0_v"], B2_ratio_h=varB2_h / M["var_h"], B2_ratio_v=varB2_v / M["var_v"],
                   sf_h=E["sf_h"] / M["V0_h"], sf_v=E["sf_v"] / M["V0_v"], share_h_top8=E["share_h_top8"], share_v_top8=E["share_v_top8"], cross_h=E["cross_h"] / M["V0_h"], cross_v=E["cross_v"] / M["V0_v"],
                   identity_h=E["identity_h"], identity_v=E["identity_v"], excess_h=E["excess_h"] / M["V0_h"], excess_v=E["excess_v"] / M["V0_v"],
                   G_quad=B["G_quadratic_top"], G_implied=B["G_implied_within_v_top"], G_implied_lr=B["G_implied_lr_v_top"], chi_within_v=B["chi_within_v_top"], chi_lr_v=B["chi_lr_v_top"], chi_rec_v=A["rec_chiabs_v"],
                   chi_within_h=B["chi_within_h_top"], chi_lr_h=B["chi_lr_h_top"], chi_rec_h=A["rec_chiabs_h"], c0_v=E["c0_v_top"], c0_h=E["c0_h_top"], weff=E["weff_top"], lam2_top_over_total=A["lam2_top_over_total"],
                   gain_cv=(M.get("gain_h_cv"), M.get("gain_v_cv")), q_v=M["q_v"], q_h=M["q_h"], m2_minus_q=(E["m2_minus_q_h"], E["m2_minus_q_v"]),
                   heat=dict(r["heat"]), n_modes_cvh=M["n_modes_cvh"], cvh_sv=M["cvh_sv"][:3])
        out[r["id"]] = row
    return out


def part2_clauses(rows):
    off = {k: r for k, r in rows.items() if not r["diagonal"]}
    cen = {k: r for k, r in off.items() if r["dataset"].endswith("c")}
    def within(r, key, tol=0.2):
        return abs(r[key + "_ratio_h"] - 1) <= tol and abs(r[key + "_ratio_v"] - 1) <= tol
    cl = {}
    c = sum(within(r, "A") for r in cen.values()); cl["P2a_brief"] = dict(rows=c, of=len(cen), met=bool(len(cen) > 0 and c == len(cen)), A_ratio_h=_stats([r["A_ratio_h"] for r in cen.values()]), A_ratio_v=_stats([r["A_ratio_v"] for r in cen.values()]),
                                                                        A_ratio_landed_h=_stats([r["A_ratio_landed_h"] for r in cen.values()]), A_ratio_landed_v=_stats([r["A_ratio_landed_v"] for r in cen.values()]), declared="within 20 percent on both layers of every centered off-diagonal row")
    c = sum(within(r, "B") for r in off.values()); cl["P2b_full_linear_response"] = dict(rows=c, of=len(off), met=bool(len(off) > 0 and c == len(off)), B_ratio_h=_stats([r["B_ratio_h"] for r in off.values()]), B_ratio_v=_stats([r["B_ratio_v"] for r in off.values()]),
                                                                                       B2_ratio_h=_stats([r["B2_ratio_h"] for r in off.values()]), B2_ratio_v=_stats([r["B2_ratio_v"] for r in off.values()]), rows_B2=sum(within(r, "B2") for r in off.values()),
                                                                                       declared="within 20 percent on both layers of every centered off-diagonal and 0.1x row")
    s49 = [r for r in cen.values() if r["n_v"] == 49]
    c = sum((r["share_v_top8"] or 0) >= 0.7 and (r["share_h_top8"] or 0) >= 0.5 for r in s49)
    cl["P2c_decomposition"] = dict(rows=c, of=len(s49), met=bool(len(s49) > 0 and c == len(s49)), share_v_top8=_stats([r["share_v_top8"] for r in off.values()]), share_h_top8=_stats([r["share_h_top8"] for r in off.values()]),
                                   cross_over_V0=_stats([r["cross_v"] for r in off.values()] + [r["cross_h"] for r in off.values()]), declared="the eight tracked pairs carry at least 70 percent of the visible excess and 50 percent of the hidden on (49, 196)")
    devs = []
    for r in s49:
        for k in range(1, min(8, len(r["G_quad"]))):
            gi = r["G_implied"][k]
            if gi is not None and r["chi_within_v"][k] > 1.2 * r["c0_v"][k]:
                devs.append(abs(r["G_quad"][k] - gi))
    devs_lr = [abs(r["G_quad"][k] - r["G_implied_lr"][k]) for r in s49 for k in range(1, min(8, len(r["G_quad"]))) if r["G_implied_lr"][k] is not None and r["chi_within_v"][k] > 1.2 * r["c0_v"][k]]
    cl["P2d_gains"] = dict(n_pairs=len(devs), n_within_0p1=int(sum(d <= 0.1 for d in devs)), met=bool(len(devs) > 0 and all(d <= 0.1 for d in devs)), dev=_stats(devs), dev_lyapunov=_stats(devs_lr),
                           declared="the chi-implied gain of pairs 2 to 8 within 0.1 of the quadratic-form gain on (49, 196); read on the pairs whose within-chain chi exceeds 1.2x the independent-spin value")
    c = sum(abs(r["heat"]["predB"] - r["heat"]["measured"]) <= 0.10 for r in cen.values())
    cl["P2e_heat"] = dict(rows_B=c, rows_A=sum(abs(r["heat"]["predA"] - r["heat"]["measured"]) <= 0.10 for r in cen.values()), of=len(cen), met=bool(len(cen) > 0 and c == len(cen)),
                          measured=_stats([r["heat"]["measured"] for r in cen.values()]), predA=_stats([r["heat"]["predA"] for r in cen.values()]), predB=_stats([r["heat"]["predB"] for r in cen.values()]),
                          meas_var_form=_stats([r["heat"]["meas_var_form"] for r in cen.values()]), declared="the Gaussian form with (B)'s variances within 0.10 of the measured Q / Q_0 on every centered off-diagonal row")
    return cl


def part2_groups(rows):
    g = {}
    for r in rows.values():
        g.setdefault((r["dataset"], r["n_v"], r["nh"]), []).append(r)
    out = {}
    for (ds, nv, nh), rs in g.items():
        out[f"{ds}_{nv}_{nh}"] = dict(dataset=ds, n_v=nv, nh=nh, n=len(rs), seeds=[r["seed"] for r in rs],
                                      **{k: _stats([r[k] for r in rs]) for k in ("meas_h", "meas_v", "landed_h", "landed_v", "A_h", "A_v", "A_ratio_h", "A_ratio_v", "B_h", "B_v", "B_ratio_h", "B_ratio_v", "B2_h", "B2_v", "B2_ratio_h", "B2_ratio_v", "B_q_h", "B_q_v", "sf_h", "sf_v", "share_h_top8", "share_v_top8", "rho_A", "excess_h", "excess_v")},
                                      heat={k: _stats([r["heat"][k] for r in rs if r["heat"].get(k) is not None]) for k in ("measured", "meas_var_form", "predA", "predB", "predB_qnoise", "source_freezing", "full_node", "landed_measured")})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# tables and figures
# ---------------------------------------------------------------------------------------------------------------------
def f3(x, fmt="{:.3f}"):
    if x is None:
        return "-"
    if isinstance(x, dict):
        if x.get("n", 0) == 0:
            return "-"
        return (fmt.format(x["mean"]) + (f" ({fmt.format(x['min'])} to {fmt.format(x['max'])})" if x["n"] > 1 else ""))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, float) and not np.isfinite(x):
        return "nan"
    return fmt.format(x)


def write_tables(an):
    L = ["# Tables (task clln-e4-rkm-basisfree; every number from results/e4_rkm_basisfree/part1/*.json and part2/*.json through analysis.json)", ""]
    L += ["## Part 1: the basis-free count on the planted rows, per row", "",
          "| row | kind | step | count (E_ON 0.02) | sv1 | sv2 | sv3 | vec1 on xi_0 | vec2 on xi_1 | e_2 on W's pair | e_2 on the planted pair | e_2 landed (m2 m2h) | u_2 vs xi_1 | G along xi_1 | G along u_2 | G along xi_0 | q_v, q_h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in an["part1"]["rows"].items():
        for kind in KINDS:
            t = r["per_target"].get(kind)
            if not t:
                continue
            L.append(f"| {rid} | {kind} | {t['step']} | {t['n_modes']} | {f3(t['sv1'], '{:.4f}')} | {f3(t['sv2'], '{:.4f}')} | {f3(t['sv3'], '{:.4f}')} | {f3(t['ov1_xi0'], '{:.2f}')} | {f3(t['ov2_xi1'], '{:.2f}')} | {f3(t['e2_W'], '{:.4f}')} | {f3(t['e2_pl'], '{:.4f}')} | {f3(t['e2_landed'], '{:.4f}')} | {f3(t['u2_vs_xi1'], '{:.2f}')} | {f3(t['G_xi1'])} | {f3(t['G_u2'])} | {f3(t['G_xi0'])} | {f3(t['q_v'])}, {f3(t['q_h'])} |")
    L += ["", "## Part 1: per shape (mean (min to max) over seeds)", "",
          "| shape | n | kind | step | count | sv1 | sv2 | sv3 | vec2 on xi_1 | e_2 on W's pair | e_2 landed | G along xi_1 | G along u_2 | G along xi_0 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for shape, g in an["part1"]["groups"].items():
        for kind in KINDS:
            if kind not in g:
                continue
            t = g[kind]
            L.append(f"| {shape} ({g['n_v']}, {g['nh']}) | {g['n']} | {kind} | {f3(t['steps'], '{:.0f}')} | {f3(t['n_modes'], '{:.2f}')} | {f3(t['sv1'], '{:.4f}')} | {f3(t['sv2'], '{:.4f}')} | {f3(t['sv3'], '{:.4f}')} | {f3(t['ov2_xi1'], '{:.2f}')} | {f3(t['e2_W'], '{:.4f}')} | {f3(t['e2_landed'], '{:.4f}')} | {f3(t['G_xi1'])} | {f3(t['G_u2'])} | {f3(t['G_xi0'])} |")
    L += ["", "## Part 1: the declared clauses", "", "| clause | result | met | declared |", "|---|---|---|---|"]
    for k, v in an["part1"]["clauses"].items():
        res = {kk: vv for kk, vv in v.items() if kk not in ("met", "declared")}
        L.append(f"| {k} | {json.dumps(res, default=float)[:600]} | {v['met']} | {v['declared']} |")
    L += ["", "## Part 2: the end-state field variances of the centered rows, per row (var / V0 per layer: hidden, visible)", "",
          "| row | measured (this chain) | landed (node_end.json) | source freezing | (A) top-8 critical term on recorded chi | A / measured | (B) full linear response | B / measured | (B2) single-direction gains | B2 / measured | top-8 share of the excess h, v | cross terms h, v | heat: measured, meas-var form, A, B | count, cvh sv |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rid, r in an["part2"]["rows"].items():
        h = r["heat"]
        L.append(f"| {rid} | {f3(r['meas_h'])}, {f3(r['meas_v'])} | {f3(r['landed_h'])}, {f3(r['landed_v'])} | {f3(r['sf_h'])}, {f3(r['sf_v'])} | {f3(r['A_h'])}, {f3(r['A_v'])} | {f3(r['A_ratio_h'], '{:.2f}')}, {f3(r['A_ratio_v'], '{:.2f}')} | {f3(r['B_h'])}, {f3(r['B_v'])} | {f3(r['B_ratio_h'], '{:.2f}')}, {f3(r['B_ratio_v'], '{:.2f}')} | {f3(r['B2_h'])}, {f3(r['B2_v'])} | {f3(r['B2_ratio_h'], '{:.2f}')}, {f3(r['B2_ratio_v'], '{:.2f}')} | {f3(r['share_h_top8'], '{:.2f}')}, {f3(r['share_v_top8'], '{:.2f}')} | {f3(r['cross_h'])}, {f3(r['cross_v'])} | {f3(h['measured'])}, {f3(h['meas_var_form'])}, {f3(h['predA'])}, {f3(h['predB'])} | {r['n_modes_cvh']}, {', '.join(f3(x) for x in r['cvh_sv'])} |")
    L += ["", "## Part 2: per shape (mean (min to max) over seeds)", "", "| shape | n | measured h, v | landed h, v | A h, v | A / measured h, v | B h, v | B / measured h, v | B2 / measured h, v | B with 1 - q noise h, v | top-8 share h, v | heat measured, A, B |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, g in an["part2"]["groups"].items():
        L.append(f"| {k} | {g['n']} | {f3(g['meas_h'])}, {f3(g['meas_v'])} | {f3(g['landed_h'])}, {f3(g['landed_v'])} | {f3(g['A_h'])}, {f3(g['A_v'])} | {f3(g['A_ratio_h'], '{:.2f}')}, {f3(g['A_ratio_v'], '{:.2f}')} | {f3(g['B_h'])}, {f3(g['B_v'])} | {f3(g['B_ratio_h'], '{:.2f}')}, {f3(g['B_ratio_v'], '{:.2f}')} | {f3(g['B2_ratio_h'], '{:.2f}')}, {f3(g['B2_ratio_v'], '{:.2f}')} | {f3(g['B_q_h'])}, {f3(g['B_q_v'])} | {f3(g['share_h_top8'], '{:.2f}')}, {f3(g['share_v_top8'], '{:.2f}')} | {f3(g['heat']['measured'])}, {f3(g['heat']['predA'])}, {f3(g['heat']['predB'])} |")
    L += ["", "## Part 2: the per-pair readings of one row per shape (pairs 1 to 8: w_eff, the within-chain chi of this chain, the recorded chiabs, the independent-spin c0, the frozen linear response chi, the quadratic-form gain, the chi-implied gain)", ""]
    seen = set()
    for rid, r in an["part2"]["rows"].items():
        key = (r["dataset"], r["n_v"], r["nh"])
        if key in seen or r["diagonal"]:
            continue
        seen.add(key)
        L += [f"### {rid}", "", "| pair | w_eff | chi within (visible) | chi recorded | c0 | chi linear response | G quadratic form | G implied (within) | chi within (hidden) | chi recorded (hidden) | c0 (hidden) | chi linear response (hidden) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k in range(len(r["G_quad"])):
            L.append(f"| {k + 1} | {f3(r['weff'][k])} | {f3(r['chi_within_v'][k], '{:.2f}')} | {f3(r['chi_rec_v'][k], '{:.2f}')} | {f3(r['c0_v'][k], '{:.2f}')} | {f3(r['chi_lr_v'][k], '{:.2f}')} | {f3(r['G_quad'][k])} | {f3(r['G_implied'][k])} | {f3(r['chi_within_h'][k], '{:.2f}')} | {f3(r['chi_rec_h'][k], '{:.2f}')} | {f3(r['c0_h'][k], '{:.2f}')} | {f3(r['chi_lr_h'][k], '{:.2f}')} |")
        L.append("")
    L += ["## Part 2: the declared clauses", "", "| clause | result | met | declared |", "|---|---|---|---|"]
    for k, v in an["part2"]["clauses"].items():
        res = {kk: vv for kk, vv in v.items() if kk not in ("met", "declared")}
        L.append(f"| {k} | {json.dumps(res, default=float)[:600]} | {v['met']} | {v['declared']} |")
    (F.ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_analyze(a):
    rows1 = part1_rows(); mn = mnist_end_sv2()
    rows2 = part2_rows()
    an = dict(analyzed_at=F.utcnow(), part1=dict(rows=rows1, groups=part1_groups(rows1), clauses=part1_clauses(rows1, mn) if rows1 else {}, mnist_reference=mn, n_rows=len(rows1)),
              part2=dict(rows=rows2, groups=part2_groups(rows2), clauses=part2_clauses(rows2) if rows2 else {}, n_rows=len(rows2)))
    jdump(an, F.ROOT / "analysis.json"); write_tables(an)
    print("part1 rows", len(rows1), "part2 rows", len(rows2))
    for k, v in an["part1"]["clauses"].items():
        print(" ", k, "met", v["met"], {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and not isinstance(vv, bool)})
    for k, v in an["part2"]["clauses"].items():
        print(" ", k, "met", v["met"], {kk: vv for kk, vv in v.items() if isinstance(vv, (int, float)) and not isinstance(vv, bool)})
    return an


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = jload(F.ROOT / "analysis.json"); (F.ROOT / "figures").mkdir(exist_ok=True)
    rows1 = an["part1"]["rows"]; groups = an["part1"]["groups"]; mn = an["part1"]["mnist_reference"]
    shapes = list(groups.keys())
    if rows1:
        # figure 1: the basis-free singular values at the targets, per shape
        fig, axes = plt.subplots(1, len(shapes), figsize=(3.2 * len(shapes), 3.6), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, shape in zip(axes, shapes):
            rs = [r for r in rows1.values() if r["shape"] == shape]
            marks = dict(init="o", first_peak="^", dep2="x", kink2="s", chi2_peak="D", end="o")
            for r in rs:
                kinds = sorted([k for k in KINDS if k in r["per_target"]], key=lambda k: r["per_target"][k]["step"])
                x = [r["per_target"][k]["step"] for k in kinds]
                for key, c in (("sv1", "C0"), ("sv2", "C3"), ("sv3", "0.6")):
                    y = np.maximum([r["per_target"][k][key] if r["per_target"][k][key] is not None else np.nan for k in kinds], 1e-5)
                    ax.plot(x, y, "-", color=c, lw=0.8, alpha=0.7, label=({"sv1": "first (the mean mode)", "sv2": "second (the planted xi_1)", "sv3": "third (the noise floor)"}[key] if r is rs[0] else None))
                    for xi, yi, k in zip(x, y, kinds):
                        ax.plot(xi, yi, marks[k], color=c, ms=4, alpha=0.8, label=(f"{k}" if (r is rs[0] and key == "sv2") else None))
            ax.axhline(F.E_ON, color="k", ls="--", lw=0.8, label="E_ON 0.02 (the saturated-feature threshold)")
            if mn.get("end_max"):
                ax.axhline(mn["end_max"], color="C1", ls=":", lw=1.2, label="the largest MNIST end value of the second")
            ax.set_yscale("log"); ax.set_xlabel("update")
            ax.set_title(f"{shape} ({groups[shape]['n_v']}, {groups[shape]['nh']}), {groups[shape]['n']} seeds", fontsize=9)
        axes[0].set_ylabel("singular values of the chains' cross-covariance"); axes[-1].legend(fontsize=5, loc="lower right")
        fig.suptitle("Part 1: the basis-free ordered directions of the planted rows along training (one line per seed; markers: the targets)", fontsize=10)
        fig.tight_layout(); fig.savefig(F.ROOT / "figures" / "part1_basis_free_svals.png", dpi=130); plt.close(fig)
        # figure 2: the exact linearized gain along the second planted direction at the targets, and the overlap of the second singular vector with xi_1
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
        for shape in shapes:
            g = groups[shape]
            x = np.arange(len(KINDS)); y = [g[k]["G_xi1"]["mean"] if k in g else np.nan for k in KINDS]; e = [g[k]["G_xi1"]["sd"] if k in g else 0 for k in KINDS]
            axes[0].errorbar(x, y, yerr=e, fmt="-o", ms=4, capsize=2, label=f"{shape} ({g['n_v']}, {g['nh']})")
            y2 = [g[k]["ov2_xi1"]["mean"] if k in g else np.nan for k in KINDS]; e2 = [g[k]["ov2_xi1"]["sd"] if k in g else 0 for k in KINDS]
            axes[1].errorbar(x, y2, yerr=e2, fmt="-o", ms=4, capsize=2, label=f"{shape}")
        for ax, lab in zip(axes, ("exact linearized two-sweep gain along xi_1 (the second planted direction)", "overlap of the second cross-covariance singular vector with xi_1")):
            ax.set_xticks(np.arange(len(KINDS))); ax.set_xticklabels(["init", "first chi peak", "pair-2 departure", "second kink", "chi_2 peak", "end"], rotation=40, fontsize=7); ax.set_ylabel(lab, fontsize=8); ax.grid(alpha=0.3)
        axes[0].axhline(1.0, color="k", ls="--", lw=0.8); axes[0].legend(fontsize=6)
        fig.suptitle("Part 1: the second planted direction's gain and its identity in the chains (mean and sd over seeds)", fontsize=10)
        fig.tight_layout(); fig.savefig(F.ROOT / "figures" / "part1_gain_and_overlap.png", dpi=130); plt.close(fig)
    rows2 = an["part2"]["rows"]
    if rows2:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4))
        for ax, layer, lab in zip(axes, ("h", "v"), ("hidden layer", "visible layer")):
            for key, mk, c, name in (("A", "o", "C0", "(A) the top-8 critical term on the recorded chi"), ("B", "s", "C3", "(B) the full linear response with frozen slopes")):
                xs = [r[f"meas_{layer}"] for r in rows2.values() if not r["diagonal"]]; ys = [r[f"{key}_{layer}"] for r in rows2.values() if not r["diagonal"]]
                ax.scatter(xs, ys, marker=mk, color=c, s=28, label=name, alpha=0.8)
            lim = [0.5, max([r[f"meas_{layer}"] for r in rows2.values()] + [r[f"A_{layer}"] for r in rows2.values()]) * 1.1]
            ax.plot(lim, lim, "k-", lw=0.8); ax.fill_between(lim, [0.8 * l for l in lim], [1.2 * l for l in lim], color="k", alpha=0.08, label="20 percent band")
            ax.set_xlabel(f"measured field variance over V0, {lab}"); ax.set_ylabel("predicted"); ax.set_title(lab, fontsize=9); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=6)
        fig.suptitle("Part 2: the end-state per-node field variances of the centered rows, predicted against measured", fontsize=10)
        fig.tight_layout(); fig.savefig(F.ROOT / "figures" / "part2_predicted_vs_measured.png", dpi=130); plt.close(fig)
        # figure 4: per-pair readings of one row per off-diagonal shape
        picks = {}
        for rid, r in rows2.items():
            if not r["diagonal"] and (r["dataset"], r["n_v"], r["nh"]) not in picks:
                picks[(r["dataset"], r["n_v"], r["nh"])] = rid
        fig, axes = plt.subplots(1, len(picks), figsize=(3.6 * len(picks), 3.8), squeeze=False); axes = axes[0]
        for ax, (key, rid) in zip(axes, picks.items()):
            r = rows2[rid]; k = np.arange(1, len(r["G_quad"]) + 1)
            ax.plot(k, r["chi_within_v"], "o-", color="C0", label="within-chain chi (this chain)")
            ax.plot(k, r["chi_rec_v"], "s--", color="C1", label="recorded chiabs (the row's last checkpoint)")
            ax.plot(k, r["chi_lr_v"], "^-", color="C3", label="frozen linear response")
            ax.plot(k, r["c0_v"], "x:", color="0.4", label="independent-spin value c0")
            ax.set_xlabel("singular pair (by lambda)"); ax.set_title(f"{rid}", fontsize=8); ax.grid(alpha=0.3)
        axes[0].set_ylabel("variance of the visible amplitude u_k . v"); axes[0].legend(fontsize=6)
        fig.suptitle("Part 2: the near-onset pairs' amplitude variances, measured and predicted", fontsize=10)
        fig.tight_layout(); fig.savefig(F.ROOT / "figures" / "part2_pair_chi.png", dpi=130); plt.close(fig)
    print("figures written")
