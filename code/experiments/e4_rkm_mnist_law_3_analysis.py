"""Analysis of task clln-e4-rkm-mnist-law-3 (the driver experiments/e4_rkm_mnist_law_3.py): Part 1's clause tables (the per-pair chi, the field variances
and the heat predicted from W against the measured), Part 2's rows (the basis-free count, the second direction's onset and gain, the heat law in the
basis-free coordinate with the second window), analysis.json, tables.md and the figures."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm_noneq as Q  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_mnist_law_2 as ML2  # noqa: E402
from experiments import e4_rkm_mnist_law_3 as L3  # noqa: E402

ROOT = L3.ROOT
jdump, jload = L3.jdump, L3.jload
N_PAIRS = L3.N_PAIRS
E_ON = L3.E_ON


# ---------------------------------------------------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------------------------------------------------
def part1_rows():
    out = []
    for p in sorted((ROOT / "part1").glob("*.json")) if (ROOT / "part1").exists() else []:
        d = jload(p)
        d["diagonal"] = d["n_v"] == d["nh"]; d["centered"] = d["dataset"].endswith("c"); d["control_0p1x"] = d["id"].endswith("_r0p1")
        d["shape"] = f"({d['n_v']}, {d['nh']})"
        out.append(d)
    return out


def pair_table(d, var):
    v = d["variants"][var]; K = d["K"]
    rows = []
    for k in range(K):
        mv = d["chi_meas_within_v"][k] if d["chi_meas_within_v"] else float("nan"); mh = d["chi_meas_within_h"][k] if d["chi_meas_within_h"] else float("nan")
        rows.append(dict(k=k + 1, weff=d["weff_top"][k] if d["weff_top"] else None, lam2=d["lam2_top"][k], chi_meas_v=mv, chi_meas_h=mh, chi_pred_v=v["chi_v"][k], chi_pred_h=v["chi_h"][k],
                         ratio_v=v["chi_v"][k] / mv if mv else None, ratio_h=v["chi_h"][k] / mh if mh else None, chi_lin_v=v["chi_lin_v"][k], chi_lin_h=v["chi_lin_h"][k],
                         ratio_lin_v=v["chi_lin_v"][k] / mv if mv else None, ratio_lin_h=v["chi_lin_h"][k] / mh if mh else None, chi_lr_bf_v=(d["chi_lr_bf_v"][k] if d["chi_lr_bf_v"] else None),
                         gain_chain=v["gain_lin_chain"][k], n_modes_v=v["n_modes_v"][k], edge_mass=v["edge_mass"][k]))
    return rows


def part1_clauses(rows):
    """The declared clauses on the off-diagonal centered rows; the counts per variant."""
    out = {}
    for var in ("M", "W"):
        sel = [d for d in rows if d["centered"] and not d["diagonal"] and var in d["variants"]]
        n_above = 0; n_within = 0; n_lin_within = 0; per_row = []
        for d in sel:
            pt = pair_table(d, var)
            above = [(r, lay) for r in pt for lay in ("v", "h") if (r[f"chi_meas_{lay}"] or 0) > 2.0]
            within = [(r, lay) for r, lay in above if abs(r[f"ratio_{lay}"] - 1) <= 0.2]
            lin_within = [(r, lay) for r, lay in above if abs(r[f"ratio_lin_{lay}"] - 1) <= 0.2]
            n_above += len(above); n_within += len(within); n_lin_within += len(lin_within)
            v = d["variants"][var]
            per_row.append(dict(id=d["id"], shape=d["shape"], n_above2=len(above), n_within20=len(within), n_lin_within20=len(lin_within),
                                ratios_above2=[(r["k"], lay, round(r[f"ratio_{lay}"], 3)) for r, lay in above],
                                var_ratio_h=v["ratio_var_h"], var_ratio_v=v["ratio_var_v"], var_over_V0_h=v["var_over_V0_h"], var_over_V0_v=v["var_over_V0_v"],
                                meas_var_over_V0_h=d["measured"]["var_h"] / d["measured"]["V0_h"], meas_var_over_V0_v=d["measured"]["var_v"] / d["measured"]["V0_v"],
                                heat_meas=v["heat"]["measured"], heat_fp=v["heat"]["fixed_point"], heat_fp_mu_meas=v["heat"]["fixed_point_mu_meas"], heat_A=v["heat"]["critical_A"], heat_lin=v["heat"]["linear"],
                                heat_diff=v["heat"]["fixed_point"] - v["heat"]["measured"], heat_A_diff=v["heat"]["critical_A"] - v["heat"]["measured"],
                                q_v_diff=v["q_v_pred"] - v["q_v_meas"], q_h_diff=v["q_h_pred"] - v["q_h_meas"], mbar_rms_h=v["mbar_rms_diff_h"], mbar_rms_v=v["mbar_rms_diff_v"],
                                critA_ratio_h=v["critA_ratio_h"], critA_ratio_v=v["critA_ratio_v"], converged=v["converged"], n_outer=v["n_outer"], seconds=v["seconds"]))
        P1b = [abs(r["var_ratio_h"] - 1) <= 0.2 and abs(r["var_ratio_v"] - 1) <= 0.2 for r in per_row]
        P1c = [abs(r["heat_diff"]) <= 0.10 for r in per_row]; P1c_A = [abs(r["heat_A_diff"]) <= 0.12 for r in per_row]
        P1d = [abs(r["q_v_diff"]) <= 0.05 and abs(r["q_h_diff"]) <= 0.05 and r["mbar_rms_h"] <= 0.15 and r["mbar_rms_v"] <= 0.15 for r in per_row]
        out[var] = dict(n_rows=len(sel), n_pairs_above2=n_above, n_within20=n_within, frac_within20=(n_within / n_above if n_above else None), n_lin_within20=n_lin_within,
                        frac_lin_within20=(n_lin_within / n_above if n_above else None),
                        P1a_met=bool(n_above and n_within / n_above >= 0.8 and n_lin_within / n_above < 0.4), P1b_met=all(P1b) if per_row else None, P1b_rows=sum(P1b),
                        P1c_met=all(P1c) if per_row else None, P1c_rows=sum(P1c), P1c_A_rows=sum(P1c_A), P1d_met=all(P1d) if per_row else None, P1d_rows=sum(P1d),
                        var_ratio_h_range=[min(r["var_ratio_h"] for r in per_row), max(r["var_ratio_h"] for r in per_row)] if per_row else None,
                        var_ratio_v_range=[min(r["var_ratio_v"] for r in per_row), max(r["var_ratio_v"] for r in per_row)] if per_row else None,
                        heat_diff_range=[min(r["heat_diff"] for r in per_row), max(r["heat_diff"] for r in per_row)] if per_row else None, per_row=per_row)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------------------------------------------------
def ols(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float); n = x.size
    if n < 4 or np.ptp(x) == 0:
        return dict(slope=float("nan"), se=float("nan"), z=float("nan"), n=int(n))
    A = np.stack([np.ones(n), x], 1); coef, res, _, _ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ coef; s2 = float(r @ r) / max(n - 2, 1); cov = s2 * np.linalg.inv(A.T @ A)
    se = math.sqrt(max(cov[1, 1], 0.0))
    return dict(slope=float(coef[1]), intercept=float(coef[0]), se=se, z=float(coef[1] / se) if se > 0 else float("nan"), n=int(n))


def through_origin(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float((x @ y) / (x @ x)) if (x @ x) > 0 else float("nan")


def row_series(d):
    S, M, cfg = ML.series_of(d)
    fin = np.isfinite(M["sig_sigma_cv"])
    S["cvh"] = np.stack([M[f"cvh_sv{j + 1}"][fin] for j in range(N_PAIRS)], 1); S["n_cvh"] = M["n_modes_cvh"][fin].astype(int)
    S["cvv"] = np.stack([M[f"cvv_ev{j + 1}"][fin] for j in range(N_PAIRS)], 1) if "cvv_ev1" in M else None
    S["lin0"] = S["lin"] / S["lin"][0]; S["flips0"] = S["flips"] / S["flips"][0]
    if "unif_lin" in S:
        S["unif_lin0"] = S["unif_lin"] / S["unif_lin"][0]
    return S, M, cfg


def first_step(step, cond):
    idx = np.where(cond)[0]
    return int(step[idx[0]]) if idx.size else None


def row_reading(d):
    """One Part 2 row: the count, the onsets of the first two basis-free directions, the laws (flips, the first onset secant, the whole-row k_e), the second
    window's slope in the basis-free coordinate, the two-segment breaks of the heat against log step and whether one lies in the second direction's rise."""
    S, M, cfg = row_series(d)
    st = S["step"]; cvh = S["cvh"]; y = S["lin0"]; yu = S.get("unif_lin0")
    n_max = int(S["n_cvh"].max()); i_first2 = first_step(st, S["n_cvh"] >= 2)
    onset1 = first_step(st, cvh[:, 0] > E_ON); onset2 = first_step(st, cvh[:, 1] > E_ON)
    sat1 = first_step(st, cvh[:, 0] >= 0.9 * cvh[:, 0].max()) if cvh[:, 0].max() > E_ON else None
    out = dict(id=d.name, protocol=cfg.get("mnist_law_3", {}).get("protocol"), dataset=cfg["dataset"], arm=cfg["arm"], n_v=cfg["n_v"], nh=cfg["nh"], seed=cfg["seed"], steps=int(st[-1]),
               count_max=n_max, count_end=int(S["n_cvh"][-1]), step_first_count2=i_first2, onset1_step=onset1, onset2_step=onset2, sat1_step=sat1,
               cvh_end=cvh[-1].tolist(), cvh_sv2_max=float(cvh[:, 1].max()), cvh_sv2_end=float(cvh[-1, 1]), e_tot_end=float(S["e_tot"][-1]), f_exact_end=float(S["f_exact"][-1]),
               q_v_end=float(S["q_v"][-1]), q_h_end=float(S["q_h"][-1]), lin_end_over_init=float(y[-1]), flips_end_over_init=float(S["flips0"][-1]),
               unif_lin_end_over_init=(float(yu[-1]) if yu is not None else None), weff_end=S["weff"][-1].tolist(), chi_end=S["chi"][-1].tolist(), e_pairs_end=S["e"][-1].tolist(),
               k_f=through_origin(S["f_exact"], 1 - S["flips0"]), k_e_whole=through_origin(S["e_tot"], 1 - y), k_e_whole_unif=(through_origin(S["unif_e_tot"], 1 - yu) if yu is not None else None),
               k_e_basisfree=through_origin(cvh.sum(1), 1 - y))
    i2, sec = ML2.secant_at(S["e_tot"], y, 0.2); out["secant_e0p2"] = sec; out["secant_step"] = (int(st[i2]) if i2 is not None else None)
    i2b, secb = ML2.secant_at(cvh.sum(1), y, 0.2); out["secant_basisfree_e0p2"] = secb
    # the second window: from the first direction's saturation to the end, the heat against the second basis-free energy
    if sat1 is not None:
        sel = st >= sat1
        if sel.sum() >= 4:
            fit = ols(cvh[sel, 1], y[sel]); out["second_window"] = dict(from_step=sat1, n=int(sel.sum()), slope=fit["slope"], z=fit["z"], k_e2=-fit["slope"], cvh_sv2_range=[float(cvh[sel, 1].min()), float(cvh[sel, 1].max())],
                                                                   y_range=[float(y[sel].min()), float(y[sel].max())])
            if yu is not None:
                fitu = ols(cvh[sel, 1], yu[sel]); out["second_window"]["k_e2_unif"] = -fitu["slope"]; out["second_window"]["z_unif"] = fitu["z"]
            # the secant over the second direction's rise: between its onset and the end
            if onset2 is not None and onset2 >= sat1:
                j0 = int(np.where(st == onset2)[0][0]); out["second_window"]["secant_rise"] = float((y[j0] - y[-1]) / max(cvh[-1, 1] - cvh[j0, 1], 1e-9))
    # breaks of the heat against log step, and the second direction's rise window
    xs = np.log10(np.maximum(st, 1.0)); br = ML.segment_breaks(xs, y)
    out["breaks"] = [dict(step=float(10 ** b["x"]) if isinstance(b, dict) and "x" in b else (float(10 ** b[0]) if isinstance(b, (list, tuple)) else None), raw=str(b)[:160]) for b in br] if br else []
    if onset2 is not None:
        e2 = cvh[:, 1]; end2 = e2[-1]
        lo = first_step(st, e2 > 0.25 * end2) if end2 > 0 else None; hi = first_step(st, e2 > 0.75 * end2) if end2 > 0 else None
        out["rise2_window"] = [lo, hi]
        out["break_in_rise2"] = any(b["step"] is not None and lo is not None and hi is not None and lo <= b["step"] <= hi for b in out["breaks"])
    cs = jload(d / "count_steps.json") if (d / "count_steps.json").exists() else None
    out["count_steps"] = cs["count_steps"] if cs else []
    return out, S


def gain_check(d, reading, chains=128, sweeps=300):
    """The acceptance's gain clause: at the first count-2 checkpoint the second basis-free direction (the second singular pair of the chains' cross-covariance at
    that W) and the exact linearized gain along it on the PREVIOUS checkpoint's W (the onset) and on the end W (saturated); on count-1 rows the leading gain
    orthogonal to the first ordered direction at the end. One node chain per snapshot (data-row starts)."""
    z = np.load(d / "snaps.npz", allow_pickle=True); why = [str(w) for w in z["why"]]; cfg = jload(d / "config.json")
    D_ = C.get_data(cfg["dataset"]); X = torch.tensor(D_["spins"], dtype=torch.float64)
    rng = np.random.default_rng(20_000 + cfg["seed"]); idx = rng.choice(X.shape[0], chains, replace=True); v0 = X[idx]; burn = sweeps // 4

    def chain_at(i):
        m = L3.BF.model_at(cfg, z[f"W_{i}"], z[f"a_{i}"], z[f"b_{i}"])
        if cfg.get("mnist_law_3", {}).get("meanfix") and (d / "offsets.npz").exists():
            off = np.load(d / "offsets.npz"); m.t_q_h = torch.tensor(off["t_q_h"], dtype=torch.float64); m.t_q_v = torch.tensor(off["t_q_v"], dtype=torch.float64)
        ch = Q.chain_of(m)
        res = ML2.node_chain(ch, v0, sweeps, torch.Generator().manual_seed(999 + cfg["seed"]), burn)
        return m, ch, res

    def gains_along(ch, res, dirs_v, dirs_h):
        W = ch.W.numpy(); gh = ch.gain_h().numpy(); gv = ch.gain_v().numpy()
        Jh = (L3.SQRT2PI * gh * res["slh"].mean(0))[:, None] * W.T; Jv = (L3.SQRT2PI * gv * res["slv"].mean(0))[:, None] * W
        A = Jv @ Jh; Ah = Jh @ Jv
        return [math.sqrt(max(float(u @ A @ u), 0.0)) for u in dirs_v.T], [math.sqrt(max(float(w @ Ah @ w), 0.0)) for w in dirs_h.T]

    def basis_free_dirs(res, n_v, n_h):
        vc = res["v"]; hc = res["h"]
        Ub, sb, Vbt = np.linalg.svd(vc.T @ hc / (vc.shape[0] * math.sqrt(n_v * n_h)), full_matrices=False)
        return Ub[:, :3], Vbt[:3].T, sb[:3]
    out = {}
    i_end = why.index("end"); m_end, ch_end, res_end = chain_at(i_end)
    Ub, Vb, sb = basis_free_dirs(res_end, cfg["n_v"], cfg["nh"])
    gv_end, gh_end = gains_along(ch_end, res_end, Ub, Vb)
    W_end = ch_end.W.numpy(); U, S, Vt = np.linalg.svd(W_end, full_matrices=False)
    pg = ML2.pair_gains(W_end, ch_end.gain_h().numpy(), ch_end.gain_v().numpy(), res_end["slh"].mean(0), res_end["slv"].mean(0), U, Vt.T, s_v=np.ones(cfg["n_v"]), s_h=np.ones(cfg["nh"]),
                        V0_v=ch_end.gain_v().numpy() ** 2 * (W_end ** 2).sum(1), V0_h=ch_end.gain_h().numpy() ** 2 * (W_end ** 2).sum(0), Vp_v=np.ones(cfg["n_v"]), Vp_h=np.ones(cfg["nh"]))
    out["end"] = dict(basis_free_sv=sb.tolist(), gain_v_along_bf=gv_end, gain_h_along_bf=gh_end, gain_ord_top=pg["ord_top"], gain_ord_top_orth_u1=pg["ord_top_orth_u1"], gain_ord_pairs=pg["ord"],
                      overlap_bf2_u=[float(abs(Ub[:, 1] @ U[:, k])) for k in range(min(4, U.shape[1]))], q_v=float((res_end["v"] ** 2).mean()), q_h=float((res_end["h"] ** 2).mean()))
    pre = [w for w in why if w.startswith("pre_count_2_at_")]
    if pre:
        i_pre = why.index(pre[0]); step_at = int(pre[0].split("_at_")[1]); i_at = why.index(f"count_2") if "count_2" in why else None
        m_at, ch_at, res_at = chain_at(i_at) if i_at is not None else (None, None, None)
        if res_at is not None:
            Ub2, Vb2, sb2 = basis_free_dirs(res_at, cfg["n_v"], cfg["nh"])
            m_pre, ch_pre, res_pre = chain_at(i_pre)
            gv_pre, gh_pre = gains_along(ch_pre, res_pre, Ub2, Vb2); gv_at, gh_at = gains_along(ch_at, res_at, Ub2, Vb2)
            Up, Sp, Vpt = np.linalg.svd(ch_pre.W.numpy(), full_matrices=False)
            out["onset2"] = dict(step_count2=step_at, step_pre=int(z["step"][i_pre]), basis_free_sv_at=sb2.tolist(), gain_v_pre=gv_pre, gain_h_pre=gh_pre, gain_v_at=gv_at, gain_h_at=gh_at,
                                 overlap_bf2_with_W_pairs_pre=[float(abs(Ub2[:, 1] @ Up[:, k])) for k in range(min(6, Up.shape[1]))],
                                 gain_clause_met=bool(gv_pre[1] >= 0.95 and gv_end[1] < 1.0) if len(gv_pre) > 1 else None)
    return out


def analyze_part2(with_gains=True):
    """The gain checks (one node chain per snapshot, minutes on a (196, 784) row) are cached in the previous analysis.json by row id and end step."""
    cache = {}
    if (ROOT / "analysis.json").exists():
        for r in jload(ROOT / "analysis.json").get("part2", {}).get("rows", []):
            if "gains" in r:
                cache[(r["id"], r["steps"])] = r["gains"]
    rows = []
    for d in L3.finished_rows():
        if "bench" in d.name:
            continue
        r, S = row_reading(d)
        if with_gains and (d / "snaps.npz").exists():
            if (r["id"], r["steps"]) in cache:
                r["gains"] = cache[(r["id"], r["steps"])]
            else:
                try:
                    r["gains"] = gain_check(d, r)
                except Exception as e:  # noqa: BLE001
                    r["gains_error"] = repr(e)
        rows.append(r)
    return rows


def part2_clauses(rows):
    by_shape = {}
    for r in rows:
        by_shape.setdefault((r["n_v"], r["nh"]), []).append(r)
    two = [r for r in rows if r["count_max"] >= 2]
    gain_ok = [r for r in two if r.get("gains", {}).get("onset2", {}).get("gain_clause_met")]
    P2a = any(r["count_max"] >= 2 and r["n_v"] == 49 and r.get("gains", {}).get("onset2", {}).get("gain_clause_met") for r in rows)
    P2b = any(r["count_max"] >= 2 and r["n_v"] == 196 and r["seed"] == 0 for r in rows)
    P2c = []
    for r in two:
        sw = r.get("second_window", {})
        P2c.append(dict(id=r["id"], k_f_ok=0.95 <= (r["k_f"] or 0) <= 1.05, k_f=r["k_f"], secant_ok=(r["secant_e0p2"] is not None and 1.6 <= r["secant_e0p2"] <= 2.4), secant=r["secant_e0p2"],
                        second_ok=bool(sw and sw.get("z", 0) < -3 and 1.2 <= sw.get("k_e2", 0) <= 2.6), k_e2=sw.get("k_e2"), z2=sw.get("z"), break_in_rise2=r.get("break_in_rise2")))
    P2d = [dict(id=r["id"], k_f=r["k_f"], secant=r["secant_e0p2"], k_e_whole=r["k_e_whole"], ok=(0.95 <= (r["k_f"] or 0) <= 1.05 and r["secant_e0p2"] is not None and 1.6 <= r["secant_e0p2"] <= 2.4 and 1.3 <= (r["k_e_whole"] or 0) <= 1.7))
           for r in rows if r["count_max"] < 2]
    return dict(n_rows=len(rows), n_count2=len(two), ids_count2=[r["id"] for r in two], n_gain_clause=len(gain_ok), P2a_met=bool(P2a), P2b_met=bool(P2b), P2c=P2c, P2c_met=(all(x["k_f_ok"] and x["secant_ok"] and x["second_ok"] for x in P2c) if P2c else None),
                P2d=P2d, P2d_met=(all(x["ok"] for x in P2d) if P2d else None))


# ---------------------------------------------------------------------------------------------------------------------
# tables, figures, commands
# ---------------------------------------------------------------------------------------------------------------------
def f3(x, fmt="{:.3f}"):
    if x is None:
        return "-"
    try:
        if isinstance(x, float) and not np.isfinite(x):
            return "nan"
        return fmt.format(x)
    except (TypeError, ValueError):
        return str(x)


def write_tables(p1rows, p1c, p2rows, p2c):
    L = ["# Tables of task clln-e4-rkm-mnist-law-3 (generated by experiments/e4_rkm_mnist_law_3_analysis.py; every number from results/e4_rkm_mnist_law_3/)", ""]
    L += ["## Part 1: the end-state heat from W alone (per row and variant; chi in spin^2 units, the independent-spin value c0 under 1; var over V0 the layer mean)", "",
          "| row | variant | pairs with measured chi above 2 (layer): predicted / measured | within 20 percent | linear response within 20 | var/V0 pred (h, v) | var/V0 meas (h, v) | ratio (h, v) | reader A with predicted chi: ratio (h, v) | heat: meas / fixed point / A / linear | q_v, q_h pred vs meas | mbar rms diff (h, v) | converged (outer) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in p1rows:
        for var in ("M", "W"):
            if var not in d["variants"]:
                continue
            v = d["variants"][var]; pt = pair_table(d, var)
            above = [f"{r['k']}{lay}: {f3(r[f'chi_pred_{lay}'], '{:.2f}')} / {f3(r[f'chi_meas_{lay}'], '{:.2f}')}" for r in pt for lay in ("v", "h") if (r[f"chi_meas_{lay}"] or 0) > 2.0]
            n_w = sum(1 for r in pt for lay in ("v", "h") if (r[f"chi_meas_{lay}"] or 0) > 2.0 and abs(r[f"ratio_{lay}"] - 1) <= 0.2)
            n_l = sum(1 for r in pt for lay in ("v", "h") if (r[f"chi_meas_{lay}"] or 0) > 2.0 and abs(r[f"ratio_lin_{lay}"] - 1) <= 0.2)
            heat = v["heat"]
            heat_str = "diagonal" if d["diagonal"] else f"{f3(heat['measured'])} / {f3(heat['fixed_point'])} / {f3(heat['critical_A'])} / {f3(heat['linear'])}"
            L.append(f"| {d['id']} | {var} | {'; '.join(above) if above else 'none'} | {n_w} of {len(above)} | {n_l} of {len(above)} | {f3(v['var_over_V0_h'])}, {f3(v['var_over_V0_v'])} | "
                     f"{f3(d['measured']['var_h'] / d['measured']['V0_h'])}, {f3(d['measured']['var_v'] / d['measured']['V0_v'])} | {f3(v['ratio_var_h'])}, {f3(v['ratio_var_v'])} | {f3(v['critA_ratio_h'])}, {f3(v['critA_ratio_v'])} | "
                     f"{heat_str} | "
                     f"{f3(v['q_v_pred'])}, {f3(v['q_h_pred'])} vs {f3(v['q_v_meas'])}, {f3(v['q_h_meas'])} | {f3(v['mbar_rms_diff_h'])}, {f3(v['mbar_rms_diff_v'])} | {v['converged']} ({v['n_outer']}) |")
    L += ["", "### Part 1 clauses (off-diagonal centered rows)", ""]
    for var, c in p1c.items():
        L.append(f"- variant {var}: rows {c['n_rows']}; pairs with measured chi above 2: {c['n_pairs_above2']}, predicted within 20 percent {c['n_within20']} ({f3(c['frac_within20'])}), the linear response within 20 percent "
                 f"{c['n_lin_within20']} ({f3(c['frac_lin_within20'])}); P1a {c['P1a_met']}; P1b (both layers' variances within 20 percent) {c['P1b_rows']} of {c['n_rows']} rows, ranges h {c['var_ratio_h_range']} v {c['var_ratio_v_range']}; "
                 f"P1c (heat within 0.10) {c['P1c_rows']} of {c['n_rows']}, range {c['heat_diff_range']}; reader A with the predicted chi within 0.12: {c['P1c_A_rows']}; P1d (the ordered state from W) {c['P1d_rows']} of {c['n_rows']}")
    L += ["", "### Part 1 per-pair readings (every tracked pair, variant W then M; ratio = predicted over measured within-chain; lin = the frozen linear response of the same fixed point)", "",
          "| row | variant | k | w_eff | chi meas v | pred v | ratio v | lin ratio v | chi meas h | pred h | ratio h | lin ratio h | chain gain |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for d in p1rows:
        for var in ("W", "M"):
            if var not in d["variants"]:
                continue
            for r in pair_table(d, var):
                L.append(f"| {d['id']} | {var} | {r['k']} | {f3(r['weff'], '{:.2f}')} | {f3(r['chi_meas_v'], '{:.2f}')} | {f3(r['chi_pred_v'], '{:.2f}')} | {f3(r['ratio_v'], '{:.2f}')} | {f3(r['ratio_lin_v'], '{:.2f}')} | "
                         f"{f3(r['chi_meas_h'], '{:.2f}')} | {f3(r['chi_pred_h'], '{:.2f}')} | {f3(r['ratio_h'], '{:.2f}')} | {f3(r['ratio_lin_h'], '{:.2f}')} | {f3(r['gain_chain'], '{:.2f}')} |")
    L += ["", "## Part 2: a second ordered direction on MNIST (per row)", "",
          "| row | protocol | shape | seed | count max / end | first count-2 step | onsets (bf1, bf2) | sat1 step | cvh_sv end (1, 2, 3) | e_tot end | q_v, q_h end | lin end / init | flips end / init | k_f | secant at e 0.2 | k_e whole | second window: k_e2 (z), n | break in rise 2 | gain along bf2: pre-onset, end | gain top orth u1 end |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in p2rows:
        sw = r.get("second_window") or {}; g = r.get("gains", {}); o2 = g.get("onset2", {}); ge = g.get("end", {})
        L.append(f"| {r['id']} | {r['protocol']} | ({r['n_v']}, {r['nh']}) | {r['seed']} | {r['count_max']} / {r['count_end']} | {r['step_first_count2']} | {r['onset1_step']}, {r['onset2_step']} | {r['sat1_step']} | "
                 f"{', '.join(f3(x) for x in r['cvh_end'][:3])} | {f3(r['e_tot_end'])} | {f3(r['q_v_end'])}, {f3(r['q_h_end'])} | {f3(r['lin_end_over_init'])} | {f3(r['flips_end_over_init'])} | {f3(r['k_f'])} | {f3(r['secant_e0p2'])} | {f3(r['k_e_whole'])} | "
                 f"{f3(sw.get('k_e2'))} ({f3(sw.get('z'), '{:.1f}')}), {sw.get('n', '-')} | {r.get('break_in_rise2', '-')} | {f3((o2.get('gain_v_pre') or [None, None])[1] if o2 else None)}, {f3((ge.get('gain_v_along_bf') or [None, None])[1] if ge else None)} | {f3(ge.get('gain_ord_top_orth_u1'))} |")
    L += ["", "### Part 2 clauses", "", f"- rows {p2c['n_rows']}, rows reaching a basis-free count of 2: {p2c['n_count2']} {p2c['ids_count2']}, with the gain clause met {p2c['n_gain_clause']}; P2a {p2c['P2a_met']}; P2b {p2c['P2b_met']}; P2c {p2c['P2c_met']}; P2d {p2c['P2d_met']}"]
    for x in p2c["P2c"]:
        L.append(f"  - {x['id']}: k_f {f3(x['k_f'])} ({x['k_f_ok']}), onset secant {f3(x['secant'])} ({x['secant_ok']}), second window k_e2 {f3(x['k_e2'])} at z {f3(x['z2'], '{:.1f}')} ({x['second_ok']}), break in the rise {x['break_in_rise2']}")
    for x in p2c["P2d"]:
        L.append(f"  - count-1 row {x['id']}: k_f {f3(x['k_f'])}, onset secant {f3(x['secant'])}, whole-row k_e {f3(x['k_e_whole'])} ({x['ok']})")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_analyze(a):
    p1 = part1_rows(); p1c = part1_clauses(p1)
    p2 = analyze_part2(); p2c = part2_clauses(p2)
    jdump(dict(generated=L3.utcnow(), part1=dict(rows=[dict(id=d["id"], shape=d["shape"], variants={v: {k: val for k, val in d["variants"][v].items() if k != "hist"} for v in d["variants"]}, measured=d["measured"]) for d in p1], clauses=p1c),
               part2=dict(rows=p2, clauses=p2c)), ROOT / "analysis.json")
    write_tables(p1, p1c, p2, p2c)
    print(json.dumps(dict(part1={v: {k: val for k, val in c.items() if k != "per_row"} for v, c in p1c.items()}, part2={k: val for k, val in p2c.items() if k not in ("P2c", "P2d")}), indent=1, default=float))


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    p1 = part1_rows()
    if p1:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6)); done_lab = set()

        def lab(key, text):
            if key in done_lab:
                return None
            done_lab.add(key); return text
        for d in p1:
            if d["diagonal"] or not d["centered"]:
                continue
            for var, mk in (("W", "o"), ("M", "s")):
                if var not in d["variants"]:
                    continue
                pt = pair_table(d, var)
                for lay, col in (("v", "C0"), ("h", "C3")):
                    x = [r[f"chi_meas_{lay}"] for r in pt]; y = [r[f"chi_pred_{lay}"] for r in pt]; yl = [r[f"chi_lin_{lay}"] for r in pt]
                    axes[0].scatter(x, y, marker=mk, c=col, alpha=0.7, s=22, label=lab(("chi", var, lay), f"variant {var}, {'visible' if lay == 'v' else 'hidden'} layer"))
                    if var == "W":
                        axes[0].scatter(x, yl, marker="x", c="0.5", s=16, label=lab(("lin",), "linear response at the same fixed point"))
                v = d["variants"][var]; mv = d["measured"]
                axes[1].scatter([mv["var_h"] / mv["V0_h"]], [v["var_over_V0_h"]], marker=mk, c="C3"); axes[1].scatter([mv["var_v"] / mv["V0_v"]], [v["var_over_V0_v"]], marker=mk, c="C0")
                axes[2].scatter([v["heat"]["measured"]], [v["heat"]["fixed_point"]], marker=mk, c="C2", label=lab(("fp", var), f"fixed point, variant {var}"))
                axes[2].scatter([v["heat"]["measured"]], [v["heat"]["critical_A"]], marker=mk, c="C1", alpha=0.6, label=lab(("A", var), f"reader A with the predicted chi, variant {var}"))
                axes[2].scatter([v["heat"]["measured"]], [v["heat"]["linear"]], marker="x", c="0.5", label=lab(("linh",), "linear response"))
        for ax, t, lim in ((axes[0], "pair variance chi_k: predicted against measured within-chain", (0, 8)), (axes[1], "per-node field variance over V0 (layer means): predicted against measured", (0, 3.5)), (axes[2], "end-state heat Q / Q0: predicted against measured", (-0.1, 0.7))):
            ax.plot(lim, lim, "k-", lw=0.8); ax.plot(lim, [0.8 * lim[0], 0.8 * lim[1]], "k:", lw=0.6); ax.plot(lim, [1.2 * lim[0], 1.2 * lim[1]], "k:", lw=0.6)
            ax.set_xlim(lim); ax.set_ylim(lim); ax.set_title(t, fontsize=9); ax.set_xlabel("measured"); ax.set_ylabel("predicted")
        axes[0].legend(fontsize=7); axes[2].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_predicted_vs_measured.png", dpi=130); plt.close(fig)
    rows = [d for d in L3.finished_rows() if "bench" not in d.name]
    if rows:
        n = len(rows); fig, axes = plt.subplots(n, 2, figsize=(13, 3.1 * n), squeeze=False)
        for i, d in enumerate(rows):
            S, M, cfg = row_series(d); st = np.maximum(S["step"], 1); cvh = S["cvh"]
            ax = axes[i, 0]
            for j in range(3):
                ax.semilogx(st, cvh[:, j], label=f"basis-free energy, direction {j + 1}")
            ax.axhline(E_ON, color="0.5", ls=":", lw=0.8); ax.set_ylabel("singular values of <v h^T>_c / sqrt(Nv Nh)")
            ax.set_title(f"{d.name}: {cfg.get('mnist_law_3', {}).get('protocol')}", fontsize=9); ax.legend(fontsize=7); ax.set_xlabel("update")
            ax2 = axes[i, 1]; y = S["lin0"]
            ax2.semilogx(st, y, "C3", label="linearized entropy production over its init (the heat)")
            ax2.semilogx(st, S["flips0"], "C0", label="flips per sweep over init")
            if "unif_lin0" in S:
                ax2.semilogx(st, S["unif_lin0"], "C3", ls="--", lw=0.8, label="uniform-gain companion chain")
            on1 = first_step(S["step"], cvh[:, 0] > E_ON); on2 = first_step(S["step"], cvh[:, 1] > E_ON)
            if on1:
                ax2.axvline(on1, color="C1", ls="--", lw=0.9, label="onset of direction 1")
            if on2:
                ax2.axvline(on2, color="C2", ls="--", lw=0.9, label="onset of direction 2")
            ax2.set_ylim(0, max(1.25, 1.05 * float(np.nanmax(y)))); ax2.legend(fontsize=7); ax2.set_xlabel("update"); ax2.set_ylabel("over the init")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_energies_and_heat.png", dpi=120); plt.close(fig)
    print("figures written")
