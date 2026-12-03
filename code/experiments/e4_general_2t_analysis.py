"""Analysis of task clln-e4-general-2t: per-row readings (the layer-asymmetry reader plus the heat-law coefficient, the per-layer susceptibility peaks and the
dissipation-onset detector), the (r, rho) map, the declared predictions P1 to P11 scored from the rows (declared.json), the RKM-curve verdict rule.
Commands (registered on the driver): analyze, figures."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from experiments import e4_general_2t as G
from experiments import e4_layer_asymmetry as LA
from experiments import e4_layer_asymmetry_analysis as AN
from experiments import e4_dissipation_onset as DO

ROOT = G.ROOT
ARMS = ["paper", "rbm_y0p25", "rbm_y1", "rbm_y4", "rbm_1t"]
SHAPES = G.SHAPES
YOF = {"paper": 1.0, "rbm_y0p25": 0.25, "rbm_y1": 1.0, "rbm_y4": 4.0}


def rid_of(shape, arm, seed):
    G.install()
    ds, nh = LA.SHAPES[shape]
    return LA.row_id(shape, arm, seed)


def smooth3(y):
    return DO.smooth3(y)


def first_peak(step, y):
    y = smooth3(np.asarray(y, float)); top = np.nanmax(y)
    for i in range(1, y.size - 1):
        if y[i] >= y[i - 1] and y[i] >= y[i + 1] and y[i] >= 0.5 * top:
            return i
    return int(np.nanargmax(y))


def extra(rid, nv, nh):
    d = ROOT / "runs" / rid
    M = DO.load_metrics(d); fin = np.isfinite(M["e_tot"]); st = M["step"][fin]
    out = {}
    e = M["e_tot"][fin]; sl = M["sig_sigma_lin_cv"][fin]; n = nv + nh
    s0 = float(np.nanmean(sl[:5])) / n
    out["sigma_lin_init_per_spin"] = s0
    ok = np.where(e >= 0.2)[0]
    if abs(s0) > 1e-3 and ok.size:
        i = int(ok[0]); out["k_e"] = float((1 - sl[i] / np.nanmean(sl[:5])) / e[i]); out["k_e_at_e"] = float(e[i]); out["k_e_step"] = int(st[i])
    else:
        out["k_e"] = None
    out["sigma_total_ratio_end"] = float(M["sig_sigma_per_spin"][fin][-1] / max(np.nanmean(M["sig_sigma_per_spin"][fin][:5]), 1e-30))
    # the connected within-well peaks of the two layers and the slaving identity
    if "chiabs_u1" in M:
        cv = M["chiabs_u1"][fin]; ch = M["chiabsh_u1"][fin]; i = first_peak(st, cv)
        mv, mh = M["mabs_u1"][fin][i], M["mabsh_u1"][fin][i]
        K2 = (mh / mv) ** 2 if mv > 0 else float("nan")
        out.update(peak_step=int(st[i]), chiabs_v_peak=float(cv[i]), chiabs_h_peak=float(ch[i]), c_v=float(cv[i] / math.sqrt(nv)), c_h=float(ch[i] / math.sqrt(nh)),
                   m_h_over_m_v=float(mh / mv) if mv > 0 else None, slaving_ratio=float(ch[i] / ((nh / nv) * K2 * cv[i])) if np.isfinite(K2) and cv[i] > 0 else None)
    # the declared detector, readings lin / dEh / flips, first hit on the first basis-free count onset
    try:
        rd = DO.row_detections(d); refs = DO.references(rd["M"], rd["fin"], rd["cfg"]); det = {}
        for name, v in rd["det"].items():
            al = v["alarms"]; bc = rd["M"]["bf_count"][rd["fin"]]; stp = rd["M"]["step"][rd["fin"]]; ref0 = int(stp[int(np.argmax(bc >= 1))]) if (bc >= 1).any() else None
            rx = [math.log10(ref0 + 10.0)] if ref0 is not None else []
            hits, fa, un = DO.match(al, rx, True)
            det[name] = dict(n_alarms=len(al), hit=bool(hits and hits[0]["hit"]) if hits else None, n_false=len(fa), y_end_rel=v["y_end_rel"],
                             onset_err=hits[0].get("onset_err") if hits and hits[0]["hit"] else None)
        out["detector"] = det; out["ref_count_onset"] = ref0
    except Exception as ex:  # noqa: BLE001
        out["detector_error"] = repr(ex)
    return out


def all_rows():
    G.install(); rows = []
    for shape in SHAPES:
        ds, nh = LA.SHAPES[shape]; nv = LA.C.DATASETS[ds]["n_v"]
        for arm in ARMS:
            for seed in G.SEEDS:
                rid = rid_of(shape, arm, seed)
                try:
                    r = AN.row_reading(rid)
                except Exception:  # noqa: BLE001
                    r = None
                if r is None:
                    continue
                cfg = LA.jload(ROOT / "runs" / rid / "config.json")
                r["shape"] = shape; r["rho"] = cfg["general_2t"]["rho"]; r["y"] = cfg["general_2t"]["y"]
                r.update({k: v for k, v in extra(rid, nv, nh).items()}); r.pop("series", None); rows.append(r)
    return rows


def group(rows):
    g = {}
    for r in rows:
        g.setdefault((r["shape"], r["arm"]), []).append(r)
    return g


def sget(rs, f):
    return AN.stats([f(r) for r in sorted(rs, key=lambda r: r["seed"])])


def cell(rs):
    """The per-cell summary of the readings over seeds."""
    L = {}
    def S(name, f):
        L[name] = sget(rs, f)
    S("onset", lambda r: r["onset_half_e"])
    S("t50_recon", lambda r: r["t50_recon"]); S("t90_recon", lambda r: r["t90_recon"])
    S("sigma_init", lambda r: r["sigma_init"]); S("sigma_lin_init", lambda r: r["sigma_lin_init_per_spin"])
    S("sigma_30k", lambda r: r["sigma_30k"]); S("sigma_end", lambda r: r["sigma_end"])
    S("entropy_end", lambda r: r["entropy_produced_end"])
    S("bf_max", lambda r: r["bf_count_max"]); S("e_tot_end", lambda r: r["e_tot_end"])
    S("k_e", lambda r: r["k_e"]); S("c_v", lambda r: r.get("c_v")); S("c_h", lambda r: r.get("c_h"))
    S("m_ratio", lambda r: r.get("m_h_over_m_v")); S("slaving", lambda r: r.get("slaving_ratio"))
    S("peak_step", lambda r: r.get("peak_step"))
    for step in (30000, 120000):
        for m in ("probe", "recon"):
            S(f"{m}_{step // 1000}k", lambda r, m=m, step=step: r["snap"][step][m] if step in r["snap"] else None)
        for m in ("kl_uniform", "n_classes_ge1pct", "hops_per_1000", "m_mean_abs", "nn_dist", "corr_err_rms", "iact_class_median"):
            S(f"{m}_{step // 1000}k", lambda r, m=m, step=step: ((r["snap"].get(step) or {}).get("gen") or {}).get(m))
    S("probe_gain", lambda r: r["probe_gain_end"]); S("raw_probe", lambda r: r["raw_probe"])
    for nm in ("lin", "dEh", "flips"):
        L[f"det_{nm}_hit"] = AN.stats([float(r["detector"][nm]["hit"]) if r.get("detector", {}).get(nm, {}).get("hit") is not None else None for r in rs])
        L[f"det_{nm}_alarms"] = AN.stats([r["detector"][nm]["n_alarms"] if nm in r.get("detector", {}) else None for r in rs])
    L["rho"] = float(np.mean([r["rho"] for r in rs])); L["n"] = len(rs)
    return L


def pair(rs_a, rs_b, f):
    """Paired (by seed) a - b."""
    A = {r["seed"]: f(r) for r in rs_a}; B = {r["seed"]: f(r) for r in rs_b}
    ks = sorted(set(A) & set(B))
    a = [A[k] for k in ks]; b = [B[k] for k in ks]
    if len(ks) < 2 or any(v is None for v in a + b):
        return None
    return AN.compare(a, b)


def cmd_analyze(a):
    G.install(); rows = all_rows(); g = group(rows)
    out = dict(n_rows=len(rows), cells={}, pairs={})
    for (shape, arm), rs in g.items():
        out["cells"][f"{shape}|{arm}"] = cell(rs)
    # paired comparisons at fixed shape: every y row against the RKM-curve row (rbm_y1) and the circuit against rbm_y1
    metrics = dict(onset=lambda r: r["onset_half_e"], recon_120k=lambda r: r["snap"][120000]["recon"], probe_120k=lambda r: r["snap"][120000]["probe"],
                   t90_recon=lambda r: r["t90_recon"], sigma_init=lambda r: r["sigma_init"], entropy_end=lambda r: r["entropy_produced_end"],
                   k_e=lambda r: r["k_e"], c_h=lambda r: r.get("c_h"), c_v=lambda r: r.get("c_v"))
    for shape in SHAPES:
        base = g.get((shape, "rbm_y1"))
        if not base:
            continue
        for arm in ("paper", "rbm_y0p25", "rbm_y4", "rbm_1t"):
            rs = g.get((shape, arm))
            if rs:
                out["pairs"][f"{shape}|{arm}-rbm_y1"] = {m: pair(rs, base, f) for m, f in metrics.items()}
    # the declared predictions, scored from the cells
    out["predictions"] = score_predictions(out["cells"])
    out["verdict"] = verdict(g)
    LA.jdump(out, ROOT / "analysis.json"); write_tables(out)
    print(json.dumps(out["predictions"], indent=1)[:3000])


def c(cells, shape, arm, key, fld="mean"):
    v = cells.get(f"{shape}|{arm}", {}).get(key)
    return v[fld] if isinstance(v, dict) and v.get("n") else None


def score_predictions(cells):
    P = {}
    allc = [(k, v) for k, v in cells.items() if k.split("|")[0].startswith("m7")]
    # P1: exactly one transition everywhere
    P["P1_one_transition"] = dict(bf_max_by_cell={k: v["bf_max"]["mean"] for k, v in cells.items() if v["bf_max"]["n"]},
                                  holds=all(abs(v["bf_max"]["mean"] - 1) < 1e-9 for k, v in allc if v["bf_max"]["n"]) if allc else None)
    # P2: onset vs rho
    on = {}
    for shape in SHAPES:
        on[shape] = {arm: c(cells, shape, arm, "onset") for arm in ARMS}
    P["P2_onset"] = on
    # P3 matched rbm = circuit
    p3 = {}
    for shape in SHAPES:
        a_, b_ = c(cells, shape, "paper", "onset"), c(cells, shape, "rbm_y1", "onset")
        s_a, s_b = c(cells, shape, "paper", "sigma_init"), c(cells, shape, "rbm_y1", "sigma_init")
        r_a, r_b = c(cells, shape, "paper", "recon_120k"), c(cells, shape, "rbm_y1", "recon_120k")
        p3[shape] = dict(onset_rel=(b_ / a_ - 1) if a_ and b_ else None, sigma_rel=(s_b / s_a - 1) if s_a and s_b else None, recon_gap=(r_a - r_b) if r_a and r_b else None)
    P["P3_matched_equals_circuit"] = p3
    # P4: sigma_init as a function of |log rho|
    pts = []
    for k, v in cells.items():
        if v["sigma_init"]["n"]:
            pts.append(dict(cell=k, rho=v["rho"], sigma_init=v["sigma_init"]["mean"], sigma_lin=v["sigma_lin_init"]["mean"]))
    P["P4_sigma_vs_rho"] = sorted(pts, key=lambda p: (abs(math.log(p["rho"])), p["cell"]))
    # P5 heat law
    P["P5_k_e"] = {k: dict(rho=v["rho"], k_e=v["k_e"]["mean"], se=v["k_e"]["se"], n=v["k_e"]["n"]) for k, v in cells.items() if v["k_e"]["n"]}
    # P6 own-size
    P["P6_own_size"] = {k: dict(rho=v["rho"], c_v=v["c_v"]["mean"], c_h=v["c_h"]["mean"], m_ratio=v["m_ratio"]["mean"], slaving=v["slaving"]["mean"], peak_step=v["peak_step"]["mean"])
                        for k, v in cells.items() if v["c_v"]["n"]}
    # P7 detector
    P["P7_detector"] = {k: dict(rho=v["rho"], lin=v["det_lin_hit"]["mean"], dEh=v["det_dEh_hit"]["mean"], flips=v["det_flips_hit"]["mean"]) for k, v in cells.items() if v["det_lin_hit"]["n"]}
    # P8 / P9 / P10 / P11
    P["P8_recon_120k"] = {s: {arm: c(cells, s, arm, "recon_120k") for arm in ARMS} for s in SHAPES}
    P["P9_probe_120k"] = {s: {arm: c(cells, s, arm, "probe_120k") for arm in ARMS} for s in SHAPES}
    P["P10_generation"] = {k: dict(hops=v["hops_per_1000_120k"]["mean"], kl=v["kl_uniform_120k"]["mean"], classes=v["n_classes_ge1pct_120k"]["mean"], m_abs=v["m_mean_abs_120k"]["mean"])
                           for k, v in cells.items() if v["kl_uniform_120k"]["n"]}
    P["P11_tradeoff"] = {s: {arm: dict(onset=c(cells, s, arm, "onset"), recon=c(cells, s, arm, "recon_120k"), entropy=c(cells, s, arm, "entropy_end")) for arm in ARMS} for s in SHAPES}
    return P


def verdict(g):
    """The rank rule: per metric and shape, the RKM-curve row (rbm_y1) against every other y row (and the one-temperature row): GOOD / BAD / NEUTRAL."""
    V = {}
    lower_better = dict(onset=True, recon_120k=True, entropy_end=True, sigma_init=True, t90_recon=True, probe_120k=False)
    f = dict(onset=lambda r: r["onset_half_e"], recon_120k=lambda r: r["snap"][120000]["recon"], probe_120k=lambda r: r["snap"][120000]["probe"],
             entropy_end=lambda r: r["entropy_produced_end"], sigma_init=lambda r: r["sigma_init"], t90_recon=lambda r: r["t90_recon"])
    for shape in SHAPES:
        base = g.get((shape, "rbm_y1"))
        if not base:
            continue
        others = [a for a in ("rbm_y0p25", "rbm_y4", "rbm_1t") if g.get((shape, a))]
        # aliases: one-temperature = y 1/4 at r 16 and = y 1 at r 1 (no separate row)
        for m, fn in f.items():
            cmp = {}
            for a in others:
                p = pair(base, g[(shape, a)], fn)
                if p:
                    sgn = -1 if lower_better[m] else 1
                    better = sgn * p["diff"] > 0
                    cmp[a] = dict(diff=p["diff"], se=p["se"], beyond_2se=p["beyond_2se"], same_sign_all=p["same_sign_all"], rkm_better=bool(better))
            if not cmp:
                continue
            strong = lambda x: x["beyond_2se"] and x["same_sign_all"]
            if all(x["rkm_better"] and strong(x) for x in cmp.values()):
                lab = "GOOD"
            elif all((not x["rkm_better"]) and strong(x) for x in cmp.values()):
                lab = "BAD"
            else:
                lab = "NEUTRAL"
            V[f"{shape}|{m}"] = dict(label=lab, vs=cmp)
    return V


def fmt(x, p=4):
    return "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}g}"


def write_tables(out):
    L = ["# general two-temperature RBM: cell means over seeds (analysis.json cells)", "",
         "| shape | arm | rho | n | onset | sigma0/spin | sigma_lin0/spin | k_e | probe 120k | recon 120k | hops/1000 | KL unif | c_v | c_h | det lin | det flips |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in sorted(out["cells"], key=lambda s: (list(SHAPES).index(s.split('|')[0]), out["cells"][s]["rho"])):
        v = out["cells"][k]; sh, arm = k.split("|")
        m = lambda n_, p=3: fmt(v[n_]["mean"], p) if v[n_]["n"] else "-"
        L.append(f"| {sh} | {arm} | {v['rho']:.3g} | {v['n']} | {m('onset', 4)} | {m('sigma_init')} | {m('sigma_lin_init')} | {m('k_e')} | {m('probe_120k')} | {m('recon_120k')} | "
                 f"{m('hops_per_1000_120k')} | {m('kl_uniform_120k')} | {m('c_v')} | {m('c_h')} | {m('det_lin_hit', 2)} | {m('det_flips_hit', 2)} |")
    L += ["", "# verdict rule (declared.json rkm_curve_verdict_rule)", "", "| shape | metric | label |", "|---|---|---|"]
    for k, v in out["verdict"].items():
        sh, m = k.split("|"); L.append(f"| {sh} | {m} | {v['label']} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    out = LA.jload(ROOT / "analysis.json"); cells = out["cells"]; (ROOT / "figures").mkdir(exist_ok=True)
    keys = [("onset", "mean-mode onset (updates)", True), ("sigma_init", "sigma per spin at init", True), ("recon_120k", "reconstruction 120k", False),
            ("probe_120k", "ridge probe 120k", False), ("k_e", "heat-law k_e", False), ("c_h", "hidden constant c_h", False)]
    fig, ax = plt.subplots(2, 3, figsize=(14, 7))
    for a_, (key, lab, logy) in zip(ax.ravel(), keys):
        for shape in SHAPES:
            xs, ys, es = [], [], []
            for arm in ARMS:
                v = cells.get(f"{shape}|{arm}")
                if v and v[key]["n"] and arm != "paper":
                    xs.append(v["rho"]); ys.append(v[key]["mean"]); es.append(v[key]["se"] if v[key]["n"] > 1 else 0)
            o = np.argsort(xs)
            if xs:
                a_.errorbar(np.array(xs)[o], np.array(ys)[o], np.array(es)[o], marker="o", label=shape)
            v = cells.get(f"{shape}|paper")
            if v and v[key]["n"]:
                a_.plot([v["rho"]], [v[key]["mean"]], "k*", ms=11)
        a_.set_xscale("log"); a_.set_title(lab); a_.set_xlabel("rho = g_h / g_v")
        if logy:
            a_.set_yscale("log")
    ax[0, 0].legend(fontsize=7); fig.suptitle("general two-temperature RBM (stars: the circuit on the RKM curve)"); fig.tight_layout()
    fig.savefig(ROOT / "figures" / "vs_rho.png", dpi=110)


def register(sp):
    sp.add_parser("analyze").set_defaults(f=cmd_analyze)
    sp.add_parser("figures").set_defaults(f=cmd_figures)
