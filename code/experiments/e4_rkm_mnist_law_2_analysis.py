"""Analysis of task clln-e4-rkm-mnist-law-2 (the per-node heat law, centered MNIST and the landed data at the 0.1x rate): the heat-law scout's row
analysis (law fits, onsets, the amended detector) on this task's rows, plus the per-node forms along each row from node.npz and the W snapshots, the
ordered-pair count, the detector's count against it, the resolvable gap, and the Part 1 table; analysis.json, tables.md, figures/."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.special import erfinv

from experiments import e4_rkm_collapse as C
from experiments import e4_rkm_dissip_theory as T
from experiments import e4_rkm_mnist_law as ML
from experiments import e4_rkm_mnist_law_2 as D

jdump, jload = D.jdump, D.jload
SQRT2PI = D.SQRT2PI


def node_forms_along_row(d, S, cfg):
    """The per-node full form (derivation eq. 7) along the row from node.npz (per-node q and s at every chi checkpoint) with the shares and the squared
    couplings from the nearest W snapshot (snaps.npz: the init, the pair departures, the end), and the plain-mean form from the layer means."""
    p = d / "node.npz"; ps = d / "snaps.npz"
    if not p.exists() or not ps.exists():
        return None
    N = np.load(p); Z = np.load(ps)
    steps_n = N["step"]; steps_s = Z["step"]
    n_v, n_h = cfg["n_v"], cfg["nh"]
    beta = cfg["setting"]["beta_paper"]; g_leak = cfg["setting"]["g_leak"]
    st = S["step"]
    # the node record is written at every chi checkpoint; align to the series' steps
    pos = {int(s): i for i, s in enumerate(steps_n)}
    idx = np.array([pos.get(int(s), -1) for s in st])
    ok = idx >= 0
    full = np.full(st.size, np.nan); plain = np.full(st.size, np.nan); r_meas = np.full(st.size, np.nan)
    cache = {}
    for t in np.where(ok)[0]:
        k = int(np.argmin(np.abs(steps_s - st[t])))
        if k not in cache:
            W = Z[f"W_{k}"]; a = Z[f"a_{k}"]; b = Z[f"b_{k}"]
            Mh = np.abs(W).sum(0) + np.abs(b) + g_leak; Mv = np.abs(W).sum(1) + np.abs(a) + g_leak
            gh = math.sqrt(beta * n_v) / Mh; gv = math.sqrt(beta * n_h) / Mv
            W2 = W ** 2; V0_h = gh ** 2 * W2.sum(0); V0_v = gv ** 2 * W2.sum(1)
            P_h = SQRT2PI * V0_h / np.sqrt(1 + V0_h) / gh; P_v = SQRT2PI * V0_v / np.sqrt(1 + V0_v) / gv
            cache[k] = dict(W2=W2, gh=gh, gv=gv, V0_h=V0_h, V0_v=V0_v, p_h=P_h / P_h.sum(), p_v=P_v / P_v.sum(), r=P_v.sum() / P_h.sum())
        c = cache[k]; i = idx[t]
        q_v = N["q_v"][i].astype(float); q_h = N["q_h"][i].astype(float); s_v = N["s_v"][i].astype(float); s_h = N["s_h"][i].astype(float)
        Vh = c["gh"] ** 2 * ((1 - q_v) @ c["W2"]); Vv = c["gv"] ** 2 * (c["W2"] @ (1 - q_h))
        fh = (Vh / c["V0_h"]) * np.sqrt((1 + c["V0_h"]) / (1 + Vh)) * s_h; fv = (Vv / c["V0_v"]) * np.sqrt((1 + c["V0_v"]) / (1 + Vv)) * s_v
        Ph = float(c["p_h"] @ fh); Pv = float(c["p_v"] @ fv); r = c["r"]
        full[t] = (r * Pv - Ph) / (r - 1) if abs(r - 1) > 1e-9 else np.nan; r_meas[t] = r
        V0 = T.V0_BARE; re = T.r_eff(n_v, n_h)
        qv = float(q_v.mean()); qh = float(q_h.mean())
        phv = (1 - qh) * math.sqrt((1 + V0) / (1 + V0 * (1 - qh))) * float(s_v.mean()); phh = (1 - qv) * math.sqrt((1 + V0) / (1 + V0 * (1 - qv))) * float(s_h.mean())
        plain[t] = (re * phv - phh) / (re - 1) if abs(re - 1) > 1e-9 else np.nan
    return dict(full=full, plain=plain, r_meas=r_meas, n_snaps=int(steps_s.size), snap_steps=steps_s.tolist(), snap_why=[str(w) for w in Z["why"]])


def end_node_summary(d, cfg):
    """Amendment 3: a node-level chain on the row's END W (snaps.npz) with the circuit's per-node gains and with the uniform mean gains, from 128 data rows
    (a fixed draw), 300 sweeps, burn 75: the measured per-node heats, the field variances against V0 and the forms at the endpoint."""
    import torch
    ps = d / "snaps.npz"
    if not ps.exists():
        return None
    Z = np.load(ps); k = int(len(Z["step"]) - 1)
    W = torch.tensor(Z[f"W_{k}"]); a = torch.tensor(Z[f"a_{k}"]); b = torch.tensor(Z[f"b_{k}"])
    n_v, n_h = W.shape
    Dd = C.get_data(cfg["dataset"]); X = torch.tensor(Dd["spins"])
    idx = np.random.default_rng(5).choice(X.shape[0], 128, replace=True); v0 = X[idx].double()
    from clln_edges import rkm_noneq as Q
    beta = cfg["setting"]["beta_paper"]; g_leak = cfg["setting"]["g_leak"]
    out = dict(step=int(Z["step"][k]))
    if cfg["arm"] == "paper":
        ch = Q.CircuitChain(W, a, b, beta=beta, g_leak=g_leak)
        chu = Q.ProbitChain(W, a, b, g_h=math.sqrt(beta * n_v) / float(ch.M_h().mean()), g_v=math.sqrt(beta * n_h) / float(ch.M_v().mean()))
        chains = (("circuit", ch), ("uniform", chu))
    else:
        pr = cfg.get("probit", {})
        chains = (("probit", Q.ProbitChain(W, a, b, g_h=float(pr["g_h"]), g_v=float(pr["g_v"]))),)
    U, Sv, Vt = D.rkm.svd_np(W.numpy())
    for name, c in chains:
        res = D.node_chain(c, v0, 300, torch.Generator().manual_seed(777), 75)
        s = D.node_summary(res, c, U=U, V=Vt.T)
        keep = ("Q_over_Q0", "Q_meas_form_over_Q0", "Q_pred_form_over_Q0", "Q_full_node_over_Q0", "Q_plain_node_over_Q0", "Phi_v_over_P_v", "Phi_h_over_P_h", "r_meas", "q_v", "q_h",
                "slope_v_mean", "slope_h_mean", "var_h_mean", "var_v_mean", "V0_h_mean", "V0_v_mean", "Vp_h_mean", "Vp_v_mean", "sigma_lin_raw", "Q_from_sigma_lin_mean_gains", "Q", "Q0",
                "first_order_node", "first_order_uniform", "c_v_eff", "c_h_eff", "c_v_uniform", "c_h_uniform", "e_tot", "f_exact", "flips_per_sweep", "e_pairs")
        o = {kk: s.get(kk) for kk in keep}
        o["var_over_V0_h"] = s["var_h_mean"] / s["V0_h_mean"]; o["var_over_V0_v"] = s["var_v_mean"] / s["V0_v_mean"]
        o["gains"] = {kk: s["gains"][kk] for kk in ("weff", "gauss", "ord", "mf_factorized", "ord_top_orth_u1", "ord_top_orth_u1_overlap_u2", "ord_top", "ord_top_overlap_u1")}
        out[name] = o
    return out


def etot_onsets(S, e_on=0.03, window_dec=0.2, flat_dec=0.3, flat_tol=0.01):
    """The basis-free staircase count on e_tot (a secondary count for rows without the cvh columns): an onset is a step up from a plateau: a checkpoint j at
    which the smoothed e_tot begins a rise of at least e_on completed within window_dec decades of updates, having been flat (range under flat_tol) over the
    flat_dec decades before j. Returns the onsets (step, level before, level after)."""
    e = ML.smooth3(np.abs(np.asarray(S["e_tot"], dtype=float))); st = np.asarray(S["step"], dtype=float); lx = np.log10(st + 10.0)
    out = []; i = 1; n = e.size
    while i < n:
        # the plateau before i
        back = np.where(lx >= lx[i - 1] - flat_dec)[0]; back = back[back < i]
        flat = back.size >= 3 and (e[back].max() - e[back].min()) < flat_tol
        if flat:
            level = float(e[back].mean())
            ahead = np.where((lx <= lx[i] + window_dec) & (np.arange(n) >= i))[0]
            if ahead.size and e[ahead].max() >= level + e_on:
                k = int(ahead[np.argmax(e[ahead] >= level + e_on)])
                # the level after: the running max until the series is flat again
                out.append(dict(step=int(st[i]), level_before=level, level_after=float(e[k])))
                i = k + 1
                continue
        i += 1
    return out

def row_extra(d, S, cfg, base):
    """This task's additions to the heat-law row analysis: the per-node forms along the row (fitted k and rms against the measured heat), the pair counts,
    the detector's count against the ordered pairs, the uniform companion on its finite subset, the secant at e >= 0.2."""
    n_v, n_h = cfg["n_v"], cfg["nh"]
    y = S["lin"] / S["lin"][0] if S["lin"][0] != 0 else np.full_like(S["lin"], np.nan)
    e = S["e_tot"]
    out = dict(diagonal=bool(n_v == n_h))
    nf = node_forms_along_row(d, S, cfg)
    if nf is not None and not out["diagonal"]:
        for name in ("full", "plain"):
            f = nf[name]; ok = np.isfinite(f) & np.isfinite(y)
            fit = T.fit_k(e[ok], f[ok])
            out[f"node_{name}"] = dict(k_fit=fit["k"], rms_vs_meas=float(np.sqrt(np.mean((f[ok] - y[ok]) ** 2))) if ok.any() else None, end=float(f[ok][-1]) if ok.any() else None, meas_end=float(y[-1]))
        out["snapshots"] = dict(n=nf["n_snaps"], steps=nf["snap_steps"], why=nf["snap_why"])
        out["_node_full"] = nf["full"]; out["_node_plain"] = nf["plain"]
    # the uniform full form and the first-order form of Part X on the row's top-eight magnetizations (the heat-law scout's formula check carries them)
    on = base["onsets"]
    ordered = [o["pair"] for o in on if o["ordered"]]; departed = [o["pair"] for o in on if o["departed"]]
    dep_steps = {o["pair"]: o["dep_step"] for o in on if o["departed"]}
    out.update(n_ordered=len(ordered), ordered_pairs=ordered, n_departed=len(departed), departed_pairs=departed, dep_steps=dep_steps,
               e_end_pairs=[o["e_end"] for o in on], e_plateau_pairs=[o["e_plateau"] for o in on])
    # the gaps between consecutive departures in decades of updates and in w_eff along the later pair at its departure
    deps = sorted(dep_steps.items(), key=lambda kv: kv[1])
    gaps = []
    for (pa, sa), (pb, sb) in zip(deps[:-1], deps[1:]):
        gaps.append(dict(pairs=[pa, pb], steps=[sa, sb], decades=float(np.log10(sb + 10.0) - np.log10(sa + 10.0))))
    out["departure_gaps"] = gaps
    eo = etot_onsets(S); out["etot_onsets"] = eo; out["n_etot_onsets"] = len(eo)
    if "cvh_sv1" in S:
        cv = np.stack([S[f"cvh_sv{j + 1}"] for j in range(8) if f"cvh_sv{j + 1}" in S], 1)
        out["n_modes_cvh_end"] = int((cv[-1] > ML.E_ON).sum()); out["cvh_sv_end"] = cv[-1].tolist(); out["n_modes_cvh_max"] = int(((cv > ML.E_ON).sum(1)).max())
        out["cvh_departures"] = [int(S["step"][int(np.argmax(cv[:, j] > ML.E_ON))]) if (cv[:, j] > ML.E_ON).any() else None for j in range(cv.shape[1])]
    out["n_gaps_resolvable_0p3dec"] = int(sum(1 for g in gaps if g["decades"] >= ML.MERGE_DEC))
    fe = base["features"]
    out["detector"] = dict(n_accepted=fe["n_accepted"], accepted_pairs_strict=fe["accepted_pairs_strict"], n_accepted_matched_strict=fe["n_accepted_matched_strict"],
                           n_accepted_unmatched_strict=fe["n_accepted_unmatched_strict"], accepted_pairs=fe["accepted_pairs"], n_accepted_unmatched=fe["n_accepted_unmatched"],
                           accepted_steps=[b["step"] for b in fe["accepted"]], order_ok=fe["accepted_order_ok"],
                           found_all_ordered_strict=bool(set(ordered) <= set(fe["accepted_pairs_strict"])) if ordered else None,
                           found_all_ordered=bool(set(ordered) <= set(fe["accepted_pairs"])) if ordered else None)
    if not out["diagonal"] and (e >= 0.2).any():
        i2 = int(np.argmax(e >= 0.2))
        out["secant_0p2"] = dict(step=int(S["step"][i2]), e=float(e[i2]), y=float(y[i2]), secant=float((1 - y[i2]) / e[i2]))
        sel = (e > 0.03) & (e < 0.3)
        out["local_slope_e_0p03_0p3"] = float(-np.polyfit(e[sel], y[sel], 1)[0]) if sel.sum() > 3 else None
        out["frac_checkpoints_saturated"] = float((e >= 0.9 * e[-1]).mean())
    # the companion on its finite subset
    if "unif_lin_cv" in S or "unif_lin" in S:
        pass
    return out


def analyze_rows():
    rows = {}
    for d in D.finished_rows():
        try:
            base = ML.row_analysis(d)
        except Exception as ex:   # noqa: BLE001
            print("skip", d.name, repr(ex)); continue
        S, M, cfg = ML.series_of(d)
        fin = np.isfinite(M["sig_sigma_cv"])
        for j in range(8):
            if f"cvh_sv{j + 1}" in M:
                S[f"cvh_sv{j + 1}"] = M[f"cvh_sv{j + 1}"][fin]; S[f"cvv_ev{j + 1}"] = M[f"cvv_ev{j + 1}"][fin]
        extra = row_extra(d, S, cfg, base)
        # a row longer than the declared budget (the m14c_h784 pilot, 300000): the plan reading is its prefix to STEPS2; the full row is the budget-extension check
        if int(S["step"][-1]) > D.STEPS2 and cfg.get("tag") != "pilot300k":
            keep = S["step"] <= D.STEPS2
            St = {k: (v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == S["step"].shape else v) for k, v in S.items()}
            on_t = ML.mode_onsets(St, cfg["n_v"], cfg["nh"])
            base_t = dict(onsets=on_t, features=ML.detect_features(St, on_t, cfg["n_v"], cfg["nh"]), law=ML.law_fits(St), formula=ML.formula_check(St, cfg["n_v"], cfg["nh"]))
            extra_t = row_extra(d, St, cfg, base_t)
            base["prefix"] = dict(steps=int(D.STEPS2), law=base_t["law"], formula=base_t["formula"], onsets=on_t, features=base_t["features"],
                                  extra={k: v for k, v in extra_t.items() if not k.startswith("_")}, end=dict(lin=float(St["lin"][-1]), e_tot=float(St["e_tot"][-1]), f_exact=float(St["f_exact"][-1]), flips=float(St["flips"][-1]), q_v=float(St["q_v"][-1]), q_h=float(St["q_h"][-1])))
            base["extension"] = dict(steps=int(S["step"][-1]), end=dict(lin_over_init=float(S["lin"][-1] / S["lin"][0]), e_tot=float(S["e_tot"][-1]), n_ordered=extra["n_ordered"], n_etot_onsets=extra["n_etot_onsets"]),
                                     prefix_end=dict(lin_over_init=float(St["lin"][-1] / S["lin"][0]), e_tot=float(St["e_tot"][-1]), n_ordered=extra_t["n_ordered"], n_etot_onsets=extra_t["n_etot_onsets"]))
            # the group summary reads the prefix: swap the plan-level fields
            base["law_full"], base["onsets_full"], base["features_full"], base["formula_full"] = base["law"], base["onsets"], base["features"], base["formula"]
            base["law"], base["onsets"], base["features"], base["formula"] = base_t["law"], on_t, base_t["features"], base_t["formula"]
            extra_full = extra; extra = extra_t; extra["_node_full"] = extra_full.get("_node_full"); extra["_node_plain"] = extra_full.get("_node_plain")
            extra["node_end_note"] = "the end node chain is on the 300000 state (the row's last snapshot); the heat and e_tot are flat from 100000 to 300000"
            base["end_full"] = base["end"]; base["end"] = dict(base["end"], lin=float(St["lin"][-1]), e_tot=float(St["e_tot"][-1]), f_exact=float(St["f_exact"][-1]), flips=float(St["flips"][-1]), q_v=float(St["q_v"][-1]), q_h=float(St["q_h"][-1]), e_top8=float(St["e_top8"][-1]))
        # the uniform companion on the finite subset (companion every k-th checkpoint on the N_h 784 shapes)
        if "unif_lin_cv" in M:
            n = cfg["n_v"] + cfg["nh"]; fin = np.isfinite(M["sig_sigma_cv"]); u = M["unif_lin_cv"][fin] / n; uok = np.isfinite(u)
            if uok.sum() > 5 and abs(u[uok][0]) > 1e-12 and cfg["n_v"] != cfg["nh"]:
                yu = u[uok] / u[uok][0]; eu = M["unif_e_tot"][fin][uok]
                fu = T.fit_k(eu, yu); fl = T.fit_k(M["unif_f_exact"][fin][uok], M["unif_flips"][fin][uok] / M["unif_flips"][fin][uok][0])
                extra["uniform_subset"] = dict(n=int(uok.sum()), k_e_e_tot=fu["k"], rms_e=fu["rms"], k_f_f_exact=fl["k"], end_over_init=float(yu[-1]), min_over_init=float(np.nanmin(yu)),
                                               circuit_minus_uniform_end_over_init=float(S["lin"][-1] / S["lin"][0] - yu[-1]))
        cache = d / "node_end.json"
        if cache.exists():
            extra["node_end"] = jload(cache)
        else:
            try:
                extra["node_end"] = end_node_summary(d, cfg)
            except Exception as ex:   # noqa: BLE001
                extra["node_end"] = dict(error=repr(ex))
            if "error" not in extra["node_end"]:
                jdump(extra["node_end"], cache)
        base["extra"] = {k: v for k, v in extra.items() if not k.startswith("_")}
        base["_series"]["node_full"] = extra.get("_node_full").tolist() if extra.get("_node_full") is not None else None
        base["_series"]["node_plain"] = extra.get("_node_plain").tolist() if extra.get("_node_plain") is not None else None
        base["_series"]["slope_v_mean"] = S["slope_v_mean"].tolist(); base["_series"]["slope_h_mean"] = S["slope_h_mean"].tolist()
        base["part"] = "3" if (cfg["dataset"] in ("mnist7", "mnist14")) else "2"
        if cfg.get("tag") == "pilot300k":
            base["part"] = "2 pilot 300k"
        rows[d.name] = base
    return rows


def g(vals):
    return T.gstats(vals)


def fmt(gs, nd=3):
    if gs is None:
        return "-"
    if gs["n"] == 1:
        return f"{gs['mean']:.{nd}f}"
    return f"{gs['mean']:.{nd}f} ({gs['min']:.{nd}f} to {gs['max']:.{nd}f})"


def summarize(rows):
    groups = {}
    for r in rows.values():
        groups.setdefault(f"{r['shape']}_{r['arm']}" + ("_pilot300k" if "pilot" in r["part"] else ""), []).append(r)
    summ = {}
    for key, rs in groups.items():
        x = rs[0]["extra"]
        s = dict(shape=rs[0]["shape"], arm=rs[0]["arm"], part=rs[0]["part"], n=len(rs), seeds=sorted(r["seed"] for r in rs), n_v=rs[0]["n_v"], nh=rs[0]["nh"], ratio=rs[0]["ratio"], diagonal=x["diagonal"],
                 coefficients=T.coefficients(rs[0]["n_v"], rs[0]["nh"]))
        s["k_e_lin_e_tot"] = g([r["law"].get("lin", {}).get("e_tot", {}).get("k") for r in rs]); s["rms_e"] = g([r["law"].get("lin", {}).get("e_tot", {}).get("rms") for r in rs])
        s["k_f_f_exact"] = g([r["law"].get("flips", {}).get("f_exact", {}).get("k") for r in rs]); s["rms_f"] = g([r["law"].get("flips", {}).get("f_exact", {}).get("rms") for r in rs])
        s["k_node_full_fit"] = g([r["extra"].get("node_full", {}).get("k_fit") for r in rs]); s["rms_node_full"] = g([r["extra"].get("node_full", {}).get("rms_vs_meas") for r in rs])
        s["k_node_plain_fit"] = g([r["extra"].get("node_plain", {}).get("k_fit") for r in rs]); s["rms_node_plain"] = g([r["extra"].get("node_plain", {}).get("rms_vs_meas") for r in rs])
        s["end_meas"] = g([r["extra"].get("node_full", {}).get("meas_end") for r in rs]); s["end_node_full"] = g([r["extra"].get("node_full", {}).get("end") for r in rs]); s["end_node_plain"] = g([r["extra"].get("node_plain", {}).get("end") for r in rs])
        s["end_uniform_full"] = g([r["formula"].get("top8", {}).get("full_end") for r in rs]); s["rms_uniform_full"] = g([r["formula"].get("top8", {}).get("full_rms") for r in rs])
        s["secant_0p2"] = g([r["extra"].get("secant_0p2", {}).get("secant") for r in rs]); s["local_slope"] = g([r["extra"].get("local_slope_e_0p03_0p3") for r in rs])
        s["n_ordered"] = g([r["extra"]["n_ordered"] for r in rs]); s["n_departed"] = g([r["extra"]["n_departed"] for r in rs])
        s["n_etot_onsets"] = g([r["extra"]["n_etot_onsets"] for r in rs]); s["n_modes_cvh_end"] = g([r["extra"].get("n_modes_cvh_end") for r in rs]); s["n_modes_cvh_max"] = g([r["extra"].get("n_modes_cvh_max") for r in rs])
        s["cvh_sv_end"] = [g([r["extra"]["cvh_sv_end"][k] for r in rs if r["extra"].get("cvh_sv_end")]) for k in range(8)] if any(r["extra"].get("cvh_sv_end") for r in rs) else None
        s["e_end_pairs"] = [g([r["extra"]["e_end_pairs"][k] for r in rs]) for k in range(min(len(r["extra"]["e_end_pairs"]) for r in rs))]
        s["dep_steps"] = {str(k): g([r["extra"]["dep_steps"].get(str(k), r["extra"]["dep_steps"].get(k)) for r in rs]) for k in range(1, 9)}
        s["n_accepted"] = g([r["extra"]["detector"]["n_accepted"] for r in rs]); s["n_accepted_matched_strict"] = g([r["extra"]["detector"]["n_accepted_matched_strict"] for r in rs])
        s["n_accepted_unmatched_strict"] = g([r["extra"]["detector"]["n_accepted_unmatched_strict"] for r in rs]); s["n_accepted_unmatched"] = g([r["extra"]["detector"]["n_accepted_unmatched"] for r in rs])
        s["found_all_ordered_strict"] = [r["extra"]["detector"]["found_all_ordered_strict"] for r in rs]; s["found_all_ordered"] = [r["extra"]["detector"]["found_all_ordered"] for r in rs]
        s["order_ok"] = [r["extra"]["detector"]["order_ok"] for r in rs]
        s["n_gaps_resolvable"] = g([r["extra"]["n_gaps_resolvable_0p3dec"] for r in rs]); s["n_gaps"] = g([len(r["extra"]["departure_gaps"]) for r in rs])
        s["per_flip_end"] = g([r["law"].get("lin_per_flip", {}).get("end_over_init") for r in rs]); s["lin_end_over_init"] = g([r["end"]["lin"] / r["init"]["lin"] if r["init"]["lin"] else None for r in rs])
        s["sigma_end_over_init"] = g([r["end"]["sigma"] / r["init"]["sigma"] if r["init"]["sigma"] else None for r in rs])
        s["e_tot_end"] = g([r["end"]["e_tot"] for r in rs]); s["f_exact_end"] = g([r["end"]["f_exact"] for r in rs]); s["share_top8"] = g([r["end"].get("share_top8") for r in rs])
        s["uniform_k_e"] = g([r["extra"].get("uniform_subset", {}).get("k_e_e_tot") for r in rs]); s["uniform_end"] = g([r["extra"].get("uniform_subset", {}).get("end_over_init") for r in rs])
        s["seconds"] = g([r["seconds"] for r in rs])
        ne = [r["extra"].get("node_end") or {} for r in rs]
        for arm_name in ("circuit", "uniform", "probit"):
            vals = [x.get(arm_name) for x in ne if x.get(arm_name)]
            if vals:
                s[f"end_{arm_name}"] = {kk: g([v.get(kk) for v in vals]) for kk in ("Q_over_Q0", "Q_meas_form_over_Q0", "Q_pred_form_over_Q0", "Q_full_node_over_Q0", "Q_plain_node_over_Q0", "var_over_V0_h", "var_over_V0_v", "Phi_v_over_P_v", "Phi_h_over_P_h", "q_v", "q_h", "c_v_eff", "c_h_eff", "e_tot")}
        # the per-pair windows: pair k's break against w_eff, chi peak, the node onset
        wins = {}
        for r in rs:
            for w in r["features"]["windows"]:
                if w.get("status") == "ok":
                    wins.setdefault(w["pair"], []).append(w)
        s["windows"] = {str(k): dict(n=len(ws), n_significant=int(sum(1 for w in ws if w.get("significant"))), kink_w=g([w["kink_w"] for w in ws]), chi_peak_w=g([w.get("chi_peak_weff") for w in ws]),
                                     onset_node=g([w.get("onset_pred_node") for w in ws]), onset_uniform=g([w.get("onset_pred") for w in ws]), kink_minus_node=g([w.get("kink_minus_onset_node") for w in ws]))
                        for k, ws in sorted(wins.items())}
        summ[key] = s
    return summ


def verdict(summ, decl):
    """The declared clauses of Parts 2 and 3 read on the groups."""
    out = {}
    p2 = decl.get("part2", {}).get("predictions", {}); p3 = decl.get("part3", {}).get("predictions", {})
    for key, s in summ.items():
        v = {}
        if s["arm"] == "paper" and not s["diagonal"]:
            k = s["k_e_lin_e_tot"]
            v["k_e_in_uniform_band_1p8_2p4"] = bool(k and 1.8 <= k["mean"] <= 2.4) if k else None
            v["k_e_mean"] = k["mean"] if k else None
            v["node_full_within_0p1"] = bool(s["k_node_full_fit"] and k and abs(s["k_node_full_fit"]["mean"] - k["mean"]) <= 0.1) if (s["k_node_full_fit"] and k) else None
            v["node_plain_within_0p1"] = bool(s["k_node_plain_fit"] and k and abs(s["k_node_plain_fit"]["mean"] - k["mean"]) <= 0.1) if (s["k_node_plain_fit"] and k) else None
            v["secant_0p2_in_band"] = bool(s["secant_0p2"] and 1.6 <= s["secant_0p2"]["mean"] <= 2.4) if s["secant_0p2"] else None
        kf = s["k_f_f_exact"]
        v["k_f_in_0p95_1p15"] = bool(kf and 0.95 <= kf["mean"] <= 1.15 and 0.95 <= kf["min"] and kf["max"] <= 1.15) if kf else None
        v["n_ordered_mean"] = s["n_ordered"]["mean"] if s["n_ordered"] else None
        v["n_modes_basis_free_mean"] = s["n_modes_cvh_end"]["mean"] if s["n_modes_cvh_end"] else None; v["n_etot_onsets_mean"] = s["n_etot_onsets"]["mean"] if s["n_etot_onsets"] else None
        nb = s["n_modes_cvh_end"] or s["n_etot_onsets"]
        v["at_least_three_modes_ordered_every_seed_basis_free"] = bool(nb and nb["min"] >= 3) if nb else None
        v["at_least_three_pairs_ordered_every_seed"] = bool(s["n_ordered"] and s["n_ordered"]["min"] >= 3) if s["n_ordered"] else None
        if not s["diagonal"] and s["arm"] == "paper":
            v["detector_found_every_ordered_pair_strict"] = all(x for x in s["found_all_ordered_strict"] if x is not None) if any(x is not None for x in s["found_all_ordered_strict"]) else None
            v["detector_found_every_ordered_pair"] = all(x for x in s["found_all_ordered"] if x is not None) if any(x is not None for x in s["found_all_ordered"]) else None
            v["false_positives_strict_total"] = int(round(s["n_accepted_unmatched_strict"]["mean"] * s["n_accepted_unmatched_strict"]["n"])) if s["n_accepted_unmatched_strict"] else None
            v["false_positives_total"] = int(round(s["n_accepted_unmatched"]["mean"] * s["n_accepted_unmatched"]["n"])) if s["n_accepted_unmatched"] else None
        out[key] = v
    return out


def tables(summ, part1_table, ver):
    L = ["# Tables of task clln-e4-rkm-mnist-law-2 (every number from analysis.json and part1/part1.json; mean and range over seeds)", ""]
    L += ["## Part 2 and 3: the heat law, the flips law and the forms per shape", "",
          "| part | shape | arm | n | k_e (lin on e_tot) | rms | secant at e 0.2 | k of per-node full form | rms | k of plain-mean form | rms | k of uniform full form (end) | k_f on f_exact | rms | end heat meas / node full / plain / uniform | e_tot end | f_exact end | per flip end / init | uniform chain k_e (subset) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(summ.items(), key=lambda kv: (kv[1]["part"], kv[0])):
        L.append(f"| {s['part']} | {s['shape']} | {s['arm']} | {s['n']} | {fmt(s['k_e_lin_e_tot'])} | {fmt(s['rms_e'])} | {fmt(s['secant_0p2'], 2)} | {fmt(s['k_node_full_fit'])} | {fmt(s['rms_node_full'])} | {fmt(s['k_node_plain_fit'])} | {fmt(s['rms_node_plain'])} | "
                 f"{fmt(s['end_uniform_full'])} | {fmt(s['k_f_f_exact'])} | {fmt(s['rms_f'])} | {fmt(s['end_meas'])} / {fmt(s['end_node_full'])} / {fmt(s['end_node_plain'])} / {fmt(s['end_uniform_full'])} | {fmt(s['e_tot_end'])} | {fmt(s['f_exact_end'])} | {fmt(s['per_flip_end'])} | {fmt(s['uniform_k_e'])} |")
    L += ["", "## Part 2 and 3: the ordered pairs and the detector", "",
          "| part | shape | arm | n | pairs ordered (e_k > 0.02 at the end) | basis-free modes at the end (cvh) / max | e_tot staircase onsets | departed | e_k end p1..p6 | departure steps p1..p5 | gaps resolvable (>= 0.3 decades) of gaps | accepted onsets | matched strict | unmatched strict | unmatched (declared tol) | found every ordered pair (strict / declared) | order ok | pair-2 window: kink w, chi peak w, node onset |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(summ.items(), key=lambda kv: (kv[1]["part"], kv[0])):
        ek = ", ".join(f"{fmt(x, 3)}" for x in s["e_end_pairs"][:6])
        ds = ", ".join(fmt(s["dep_steps"][str(k)], 0) if s["dep_steps"][str(k)] else "-" for k in range(1, 6))
        w2 = s["windows"].get("2"); w2s = f"{fmt(w2['kink_w'], 2)}, {fmt(w2['chi_peak_w'], 2)}, {fmt(w2['onset_node'], 2)}" if w2 else "-"
        L.append(f"| {s['part']} | {s['shape']} | {s['arm']} | {s['n']} | {fmt(s['n_ordered'], 1)} | {fmt(s['n_modes_cvh_end'], 1)} / {fmt(s['n_modes_cvh_max'], 1)} | {fmt(s['n_etot_onsets'], 1)} | {fmt(s['n_departed'], 1)} | {ek} | {ds} | {fmt(s['n_gaps_resolvable'], 1)} of {fmt(s['n_gaps'], 1)} | {fmt(s['n_accepted'], 1)} | {fmt(s['n_accepted_matched_strict'], 1)} | "
                 f"{fmt(s['n_accepted_unmatched_strict'], 1)} | {fmt(s['n_accepted_unmatched'], 1)} | {s['found_all_ordered_strict']} / {s['found_all_ordered']} | {s['order_ok']} | {w2s} |")
    L += ["", "## Part 2 and 3: the end state read by a node-level chain (amendment 3; the circuit's gains / the uniform mean gains)", "",
          "| part | shape | arm | n | Q/Q0 measured (circuit / uniform) | Gaussian form with measured variances | source-freezing form (eq. 6) | per-node full form (eq. 7) | plain-mean form | field variance over V0: hidden, visible (circuit) | Phi_v/P_v, Phi_h/P_h (circuit) | c_v eff / uniform, c_h eff / uniform | q_v, q_h |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(summ.items(), key=lambda kv: (kv[1]["part"], kv[0])):
        ec = s.get("end_circuit") or s.get("end_probit"); eu = s.get("end_uniform")
        if not ec:
            continue
        if s["diagonal"]:
            L.append(f"| {s['part']} | {s['shape']} | {s['arm']} | {s['n']} | diagonal (Q_0 = 0) | - | - | - | - | {fmt(ec['var_over_V0_h'], 2)}, {fmt(ec['var_over_V0_v'], 2)} | {fmt(ec['Phi_v_over_P_v'], 2)}, {fmt(ec['Phi_h_over_P_h'], 2)} | - | {fmt(ec['q_v'], 2)}, {fmt(ec['q_h'], 2)} |")
            continue
        L.append(f"| {s['part']} | {s['shape']} | {s['arm']} | {s['n']} | {fmt(ec['Q_over_Q0'])} / {fmt(eu['Q_over_Q0']) if eu else '-'} | {fmt(ec['Q_meas_form_over_Q0'])} | {fmt(ec['Q_pred_form_over_Q0'])} | {fmt(ec['Q_full_node_over_Q0'])} | {fmt(ec['Q_plain_node_over_Q0'])} | "
                 f"{fmt(ec['var_over_V0_h'], 2)}, {fmt(ec['var_over_V0_v'], 2)} | {fmt(ec['Phi_v_over_P_v'], 2)}, {fmt(ec['Phi_h_over_P_h'], 2)} | {fmt(ec['c_v_eff'], 2)} / {s['coefficients']['c_v']:.2f}, {fmt(ec['c_h_eff'], 2)} / {s['coefficients']['c_h']:.2f} | {fmt(ec['q_v'], 2)}, {fmt(ec['q_h'], 2)} |")
    L += ["", "## Verdicts per group", "", "```", json.dumps(ver, indent=1, default=float), "```", ""]
    if part1_table:
        L += ["## Part 1: the landed rows (part1/part1.json)", "",
              "| row | k_e measured | k of plain-mean node form | k of uniform full form | k of first-order form on q | checkpoints at e >= 0.9 e_end | end: measured / plain node / uniform | secant at e 0.2 (e, Q/Q0) | node chain end over init: Q measured / meas-variance form / source-freezing form / per-node full form / plain | node chain end over Q0 bare: measured / forms | field variance over V0 at the end: hidden, visible | c_v eff / uniform, c_h eff / uniform | basis-free modes at the end (cvh top 3) | identity (sigma_lin diff, e_tot diff) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in part1_table:
            ne = t.get("node_end"); sec = t.get("secant")
            nes = (f"{ne['Q']:.3f} / {ne['Q_meas_form']:.3f} / {ne['Q_pred_form']:.3f} / {ne['Q_full_node']:.3f} / {ne['Q_plain']:.3f}" if ne else "-")
            cs = (f"{ne['c_v_eff']:.3f} / {ne['c_v_uniform']:.3f}, {ne['c_h_eff']:.3f} / {ne['c_h_uniform']:.3f}" if ne and ne.get("c_v_eff") is not None else "-")
            ids = (f"{ne['identity']['sigma_lin_raw_diff']:.1e}, {ne['identity']['e_tot_diff']:.1e}" if ne else "-")
            fo = ne["forms_over_init"] if ne else None
            nei = (f"{ne['Q_end_over_init']:.3f} / {fo['meas_var']:.3f} / {fo['src_freeze']:.3f} / {fo['full_node']:.3f} / {fo['plain']:.3f}" if ne else "-")
            vv = (f"{ne['var_over_V0_h']:.2f}, {ne['var_over_V0_v']:.2f}" if ne else "-")
            cv = (f"{ne['n_modes_cvh']} ({', '.join(f'{x:.3f}' for x in (ne.get('cvh_sv') or [])[:3])})" if ne else "-")
            L.append(f"| {t['id']} | {t['k_meas']:.3f} | {t['k_node_plain']:.3f} | {t['k_full']:.3f} | {t['k_first_q']:.3f} | {t['frac_sat']:.2f} | {t['end_meas']:.3f} / {t['end_node_plain']:.3f} / {t['end_full']:.3f} | "
                     f"{sec['secant']:.2f} ({sec['e']:.2f}, {sec['y']:.3f}) | {nei} | {nes} | {vv} | {cs} | {cv} | {ids} |")
        L += ["", "### Part 1: the second onset at pair 2's departure (the replayed checkpoint)", "",
              "| row | departure step | landed break w_eff | chi peak w_eff | landed node onset | landed uniform onset | w_eff,2 at departure | Gaussian paramagnetic gain G_para(u_2) | exact gain G(u_2) | factorized G_para sqrt(rho_v rho_h) | rho_v, rho_h (per node) | factorized onset 1.076 / sqrt(rho rho) | top gain orthogonal to u_1 (overlap with u_2) | G(u_1) | e_2 at departure | basis-free modes at departure / end (cvh singular values top 3) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for t in part1_table:
            d2 = t.get("dep2")
            if not d2:
                L.append(f"| {t['id']} | - (pair 2 did not depart) | | | | | | | | | | | | | |"); continue
            f3 = lambda v: '-' if v is None else f'{v:.3f}'
            L.append(f"| {t['id']} | {d2['step']} | {f3(d2['kink_w_landed'])} | {f3(d2['chi_peak_w'])} | {f3(d2['onset_node_landed'])} | {f3(d2['onset_uniform_landed'])} | {d2['weff2']:.3f} | {d2['gauss2']:.3f} | {d2['ord2']:.3f} | {d2['mf2']:.3f} | "
                     f"{d2['rho_v2']:.3f}, {d2['rho_h2']:.3f} | {d2['onset_node_var_gauss']:.3f} | {d2['ord_top_orth_u1']:.3f} ({d2['overlap_u2']:.2f}) | {d2['ord1']:.3f} | {d2['e_p2']:.3f} | "
                     f"{d2.get('n_modes_cvh')} ({', '.join(f'{x:.3f}' for x in (d2.get('cvh_sv') or [])[:3])}) / {d2.get('n_modes_cvh_end')} ({', '.join(f'{x:.3f}' for x in (d2.get('cvh_sv_end') or [])[:3])}) |")
    return "\n".join(L) + "\n"


def cmd_analyze(a):
    rows = analyze_rows()
    summ = summarize(rows)
    decl = jload(D.ROOT / "declared.json")
    ver = verdict(summ, decl)
    p1 = D.part1_summarize() if (D.ROOT / "part1").exists() else []
    jdump(dict(rows={k: {kk: vv for kk, vv in r.items() if kk != "_series"} for k, r in rows.items()}, groups=summ, verdict=ver, n_rows=len(rows)), D.ROOT / "analysis.json")
    jdump({k: r["_series"] for k, r in rows.items()}, D.ROOT / "series.json")
    open(D.ROOT / "tables.md", "w").write(tables(summ, p1, ver))
    print("rows", len(rows), "groups", list(summ))
    for key, v in ver.items():
        print(key, json.dumps(v, default=float))


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    A = jload(D.ROOT / "analysis.json"); Sr = jload(D.ROOT / "series.json")
    (D.ROOT / "figures").mkdir(exist_ok=True)
    rows = [r for r in A["rows"].values() if r["arm"] == "paper"]
    rows = sorted(rows, key=lambda r: (r["part"], r["shape"], r["seed"]))
    # Figure 1: the heat and the flips against the training coordinate with every ordered pair's departure marked
    n = len(rows); cols = 3; nr = int(math.ceil(n / cols))
    fig, axes = plt.subplots(nr, cols, figsize=(5.2 * cols, 3.4 * nr), squeeze=False)
    for ax, r in zip(axes.flat, rows):
        S = Sr[r["id"]]; st = np.array(S["step"]) + 10.0; y = np.array(S["lin"]) / S["lin"][0]; fl = np.array(S["flips"]) / S["flips"][0]
        if r["n_v"] == r["nh"]:
            y = np.array(S["lin"]) / max(abs(S["lin"][0]), 1e-30)
        ax.semilogx(st, y, "-", color="C0", label="heat (linearized entropy production) / init")
        ax.semilogx(st, fl, "-", color="C2", label="flips per sweep / init")
        if S.get("node_full") is not None:
            nf = np.array(S["node_full"], dtype=float); ax.semilogx(st[np.isfinite(nf)], nf[np.isfinite(nf)], "--", color="C3", lw=1, label="per-node full form")
        for o in r["onsets"]:
            if o["departed"]:
                ax.axvline(o["dep_step"] + 10.0, color="C1" if o["ordered"] else "0.6", ls=":", lw=1)
                ax.text(o["dep_step"] + 10.0, 1.02, f"p{o['pair']}", fontsize=7, color="C1" if o["ordered"] else "0.5", ha="center")
        for b in r["features"]["accepted"]:
            ax.axvline(b["step"] + 10.0, color="k", ls="-", lw=0.6, alpha=0.5)
        nb = r['extra'].get('n_modes_cvh_end'); nbs = f", {nb} basis-free" if nb is not None else f", {r['extra']['n_etot_onsets']} by the e_tot staircase"
        ax.set_title(f"{r['shape']} seed {r['seed']} (part {r['part']}; {r['extra']['n_ordered']} pairs by rank{nbs})", fontsize=9)
        ax.set_xlabel("training updates + 10"); ax.set_ylim(-0.1, 1.3); ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=7, loc="lower left")
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Heat and flips against the training coordinate; dotted: pair departures (orange = ordered at the end); thin black: the detector's accepted onsets", fontsize=10)
    fig.tight_layout(); fig.savefig(D.ROOT / "figures" / "heat_flips_vs_step.png", dpi=130); plt.close(fig)
    # Figure 2: the law scatter: Q / Q_0 against e_tot with the per-node form, per shape
    shapes = sorted({(r["part"], r["shape"]) for r in rows if r["n_v"] != r["nh"]})
    fig, axes = plt.subplots(1, max(len(shapes), 1), figsize=(4.6 * max(len(shapes), 1), 3.8), squeeze=False)
    for ax, (part, sh) in zip(axes.flat, shapes):
        for r in rows:
            if r["shape"] != sh or r["n_v"] == r["nh"]:
                continue
            S = Sr[r["id"]]; e = np.array(S["e_tot"]); y = np.array(S["lin"]) / S["lin"][0]
            ax.plot(e, y, ".", ms=3, label=f"seed {r['seed']} (k_e fit {r['law']['lin']['e_tot']['k']:.2f})")
            if S.get("node_full") is not None:
                nf = np.array(S["node_full"], dtype=float); ok = np.isfinite(nf); ax.plot(e[ok], nf[ok], "-", lw=0.8, color="0.3")
        co = T.coefficients(r["n_v"], r["nh"]); ee = np.linspace(0, 0.8, 50)
        ax.plot(ee, 1 - co["k_e_onset"] * ee, "--", color="0.5", lw=1, label=f"1 - {co['k_e_onset']:.2f} e (uniform-mode onset)")
        ax.set_title(f"{sh} (part {part})", fontsize=9); ax.set_xlabel("ordered energy e_tot (all pairs)"); ax.set_ylabel("heat / init"); ax.set_ylim(-0.2, 1.1); ax.grid(alpha=0.3); ax.legend(fontsize=6)
    fig.suptitle("The heat law on the new rows: measured (dots), the per-node full form (grey line), the uniform-mode first-order line (dashed)", fontsize=10)
    fig.tight_layout(); fig.savefig(D.ROOT / "figures" / "law_scatter.png", dpi=130); plt.close(fig)
    # Figure 3: the ordered energies of the top eight pairs against the training coordinate
    fig, axes = plt.subplots(nr, cols, figsize=(5.2 * cols, 3.0 * nr), squeeze=False)
    for ax, r in zip(axes.flat, rows):
        S = Sr[r["id"]]; st = np.array(S["step"]) + 10.0; E = np.array(S["e"])
        for k in range(E.shape[1]):
            ax.semilogx(st, np.abs(E[:, k]), lw=1, label=f"pair {k + 1}")
        ax.axhline(ML.E_ON, color="k", ls=":", lw=0.7)
        ax.set_title(f"{r['shape']} seed {r['seed']}", fontsize=9); ax.set_xlabel("training updates + 10"); ax.set_ylabel("|e_k|"); ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=6, ncol=2)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.suptitle("Ordered energy per singular pair (the dotted line is the departure threshold 0.02)", fontsize=10)
    fig.tight_layout(); fig.savefig(D.ROOT / "figures" / "ordered_energies.png", dpi=130); plt.close(fig)
    # Figure 4: Part 1, the landed rows: the forms' fitted k against the measured, and the secant
    p1 = jload(D.ROOT / "part1" / "part1.json") if (D.ROOT / "part1" / "part1.json").exists() else None
    if p1 and p1.get("table"):
        t = p1["table"]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        ax = axes[0]
        km = [x["k_meas"] for x in t]
        ax.plot(km, [x["k_node_plain"] for x in t], "o", label="plain-mean per-node form")
        ax.plot(km, [x["k_full"] for x in t], "s", label="uniform full form")
        ax.plot(km, [x["k_first_q"] for x in t], "^", label="first-order form on q")
        ax.plot([1.1, 1.4], [1.1, 1.4], "k-", lw=0.8); ax.plot([1.1, 1.4], [1.2, 1.5], "k:", lw=0.6); ax.plot([1.1, 1.4], [1.0, 1.3], "k:", lw=0.6)
        ax.set_xlabel("measured k_e (whole-row least squares on e_tot)"); ax.set_ylabel("fitted k of the form"); ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_title("Part 1: the forms fitted the scout's way (dotted: +-0.1)", fontsize=9)
        ax = axes[1]
        ax.plot(km, [x["secant"]["secant"] for x in t], "o", label="measured secant at the first checkpoint with e >= 0.2")
        ax.plot(km, [x["frac_sat"] for x in t], "x", label="fraction of checkpoints at e >= 0.9 e_end")
        ax.set_xlabel("measured k_e"); ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.set_title("Part 1: the secant near the onset against the whole-row fit", fontsize=9)
        fig.tight_layout(); fig.savefig(D.ROOT / "figures" / "part1_forms.png", dpi=130); plt.close(fig)
        d2 = [x for x in t if x.get("dep2")]
        if d2:
            fig, ax = plt.subplots(figsize=(7, 4))
            xs = np.arange(len(d2))
            ax.plot(xs, [x["dep2"]["kink_w_landed"] if x["dep2"]["kink_w_landed"] is not None else np.nan for x in d2], "ko", label="landed break (w_eff along u_2)")
            ax.plot(xs, [x["dep2"]["weff2"] for x in d2], "C0s", label="w_eff,2 at the departure")
            ax.plot(xs, [x["dep2"]["ord2"] for x in d2], "C3^", label="exact linearized gain G(u_2)")
            ax.plot(xs, [x["dep2"]["mf2"] for x in d2], "C1v", label="factorized G_para sqrt(rho_v rho_h)")
            ax.plot(xs, [x["dep2"]["ord_top_orth_u1"] for x in d2], "C2x", label="top gain orthogonal to u_1")
            ax.plot(xs, [x["dep2"]["onset_node_landed"] for x in d2], "C4+", label="landed node-weighted onset")
            ax.axhline(1.0, color="0.5", lw=0.8); ax.set_xticks(xs); ax.set_xticklabels([x["id"].replace("mnist", "m").replace("_paper", "") for x in d2], rotation=60, fontsize=7)
            ax.set_ylabel("gain or w_eff"); ax.legend(fontsize=6, ncol=2); ax.grid(alpha=0.3); ax.set_title("Part 1: the second pair's onset at its departure checkpoint", fontsize=9)
            fig.tight_layout(); fig.savefig(D.ROOT / "figures" / "part1_onset.png", dpi=130); plt.close(fig)
    print("figures", sorted(p.name for p in (D.ROOT / "figures").glob("*.png")))
