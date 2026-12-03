"""Task clln-e4-fss-theory: the per-layer finite-size scaling of the cascade (Part 1) and the effective equilibrium description of the
binarized Kirchhoff machine's stationary state (Part 2), on the RKM thread's machinery (clln_edges/rkm.py, clln_edges/rkm_noneq.py and the
Bachtis, off-diagonal, disorder and non-equilibrium drivers, installed under this task's root, never at import).

Commands (results under results/e4_fss_theory/):
  landed              the first-transition peaks of BOTH layers on every landed row of the RKM thread (offdiag, bachtis, noneq roots) with the
                      Bachtis estimator (B.curves_of / B.peak_first) plus the state at the peak (mean, |m|, Binder, bias, alignment, cadence)
  theory              the derived per-layer laws as numbers for every shape of the plan (predictions.json)
  declare | amend     declared.json before any new row is read; amendments dated
  static              static per-layer susceptibility scans on a planted coupling matrix (no training): the ordinary RBM and the probit machine
                      at (beta_h, beta_v), sampled with the Bachtis chains from data-like starts and with long stationary chains
  run                 a training row (the disorder driver's Run: arms rbm_pcd and rbm_t) on a shape with a dense chi cadence and an early stop
                      at the first transition's window end
  fit                 Part 2: the nested Boltzmann families (one temperature; per-node scales; full bipartite W; plus intra-hidden couplings)
                      fitted by maximum likelihood to the exact phase states pi_B, pi_A and their average on the non-equilibrium scout's
                      enumerable instances; the exact factorization check
  analyze | figures | coord
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_fss_theory"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_fss_theory_agent.json")
ROOTS = {"offdiag": results_dir("e4_rkm_offdiag"), "bachtis": results_dir("e4_rkm_bachtis"), "noneq": results_dir("e4_rkm_noneq"),
         "collapse": results_dir("e4_rkm_collapse")}
BETA = 0.1
SIGMA0 = 1e-3
G0 = 0.47798879748612494                   # <y^2> of exp(-y^4/2): sqrt(2) Gamma(3/4) / Gamma(1/4)
GC_MAX, X_STAR, X_HALF = 0.2102, 1.52, (-0.72, 3.24)   # the connected scaling function's peak (scaling_function.json)

# the static scan's shapes: (machine, N_v, N_h, beta_h, beta_v); the RBM at (1, 1) means the logistic one-temperature machine
STATIC_SHAPES = [
    ("rbm", 500, 2000, 1, 1), ("rbm", 2000, 500, 1, 1), ("rbm", 1000, 1000, 1, 1), ("rbm", 500, 500, 1, 1), ("rbm", 250, 1000, 1, 1), ("rbm", 1000, 250, 1, 1),
    ("rbm", 500, 125, 1, 1), ("rbm", 500, 250, 1, 1), ("rbm", 500, 1000, 1, 1), ("rbm", 125, 500, 1, 1), ("rbm", 250, 500, 1, 1), ("rbm", 1000, 500, 1, 1),
    ("probit", 500, 2000, BETA, BETA), ("probit", 2000, 500, BETA, BETA), ("probit", 1000, 1000, BETA, BETA), ("probit", 500, 500, BETA, BETA),
    ("probit", 500, 500, 0.2, 0.05), ("probit", 500, 500, 0.05, 0.2), ("probit", 500, 500, 0.4, 0.025),
]
STATIC_WEFF = [0.70, 0.80, 0.88, 0.94, 0.98, 1.02, 1.06, 1.10, 1.14, 1.18, 1.22, 1.26, 1.30, 1.36, 1.44, 1.55]
# the training series of the brief (the ordinary RBM at fixed N_v 500 and fixed N_h 500); (500, 500), (500, 2000), (2000, 500) are on main
TRAIN_SHAPES = {"v500_h125": (500, 125), "v500_h250": (500, 250), "v500_h1000": (500, 1000), "v125_h500": (125, 500), "v250_h500": (250, 500), "v1000_h500": (1000, 500)}
# landed peak steps of the RBM rows (results/e4_fss_theory/landed_peaks.md), for the budget law of the new rows
LANDED_RBM_PEAK_STEPS = {(500, 2000): 678, (500, 500): 930, (2000, 500): 326, (250, 1000): 1360, (1000, 250): 660, (100, 400): 5112, (400, 100): 1764,
                         (200, 200): 2536, (1000, 1000): 430, (2000, 2000): 208}
LANDED_RBMT_PEAK_STEPS = {(500, 2000): 1147, (500, 500): 1613, (2000, 500): 947, (250, 1000): 1607, (1000, 250): 1353, (100, 400): 4308, (400, 100): 2236,
                          (200, 200): 2460, (1000, 1000): 1040}


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(str(type(o)))


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(msg, name="log.txt"):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(ROOT / name, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# the theory: bulk factors and the per-layer laws
# ---------------------------------------------------------------------------------------------------------------------
_GH_X, _GH_W = np.polynomial.hermite_e.hermegauss(80)


def gauss_mean(f, D):
    """E_z f(D z), z standard normal (probabilists' Hermite quadrature)."""
    return float(np.sum(_GH_W * f(D * _GH_X)) / np.sum(_GH_W))


def rbm_sigma(n_v, n_h):
    return 0.632 / (math.sqrt(n_v) + math.sqrt(n_h))                     # the Bachtis init rule of the thread (B.rbm_sigma0; BULK_WEFF_INIT = 2 sqrt 0.1)


def layer_factors(machine, n_v, n_h, beta_h=BETA, beta_v=BETA):
    """r_v, r_h (the layers' mean conditional spin variances in the bulk), the gain ratio rho and the size ratio x at g = 1."""
    x = n_v / n_h
    if machine == "rbm":
        s = rbm_sigma(n_v, n_h)
        Dh2, Dv2 = n_v * s * s, n_h * s * s                              # the hidden field's bulk variance is the visible layer's size times sigma^2
        q_h = gauss_mean(lambda u: np.tanh(u) ** 2, math.sqrt(Dh2)); q_v = gauss_mean(lambda u: np.tanh(u) ** 2, math.sqrt(Dv2))
        r_v, r_h = 1 - q_v, 1 - q_h
        rho = x * r_h / r_v                                              # K_h / K_v = lambda N_v r_h / (lambda N_h r_v)
        return dict(r_v=r_v, r_h=r_h, rho=rho, x=x, D_h2=Dh2, D_v2=Dv2, sigma=s)
    # the probit machines: D^2 = pi beta / 2 on both layers at the init normalisation, q = (2/pi) asin(D^2 / (1 + D^2))
    Dh2, Dv2 = math.pi * beta_h / 2, math.pi * beta_v / 2
    q_h = (2 / math.pi) * math.asin(Dh2 / (1 + Dh2)); q_v = (2 / math.pi) * math.asin(Dv2 / (1 + Dv2))
    rho = math.sqrt(beta_h * n_v / (beta_v * n_h))
    return dict(r_v=1 - q_v, r_h=1 - q_h, rho=rho, x=x, D_h2=Dh2, D_v2=Dv2)


def per_layer_law(machine, n_v, n_h, beta_h=BETA, beta_v=BETA):
    """The derived numbers at g = 1 (notes.md 1.2 and 1.3): the effective sizes, the ratio chi_h / chi_v, the zero-field static peak heights of
    chi (both wells, X = 0) and of the connected chiabs (X* = 1.52), the width of the connected rise in g, and the pieces c_v, v_v."""
    f = layer_factors(machine, n_v, n_h, beta_h, beta_v)
    r_v, r_h, rho, x = f["r_v"], f["r_h"], f["rho"], f["x"]
    if machine == "rbm":
        # F_h(m) = E tanh(K_h^0 m + D z): slope K_h = K_h^0 r_h, cubic C_h = K_h^0^3 E[-tanh'''(D z)] / 6 with -tanh''' = 2 sech^4 - 4 sech^2 tanh^2
        t3 = lambda D: gauss_mean(lambda u: 2 / np.cosh(u) ** 4 - 4 * np.tanh(u) ** 2 / np.cosh(u) ** 2, D)
        Kh = math.sqrt(rho); Kv = 1 / Kh                                 # at g = 1
        Kh0, Kv0 = Kh / r_h, Kv / r_v
        Ch = Kh0 ** 3 * t3(math.sqrt(f["D_h2"])) / 6; Cv = Kv0 ** 3 * t3(math.sqrt(f["D_v2"])) / 6
        c_v = Kv * Ch + Cv * Kh ** 3; c_h = Kh * Cv + Ch * Kv ** 3
    else:
        Kh = math.sqrt(rho); Kv = 1 / Kh
        c_v = (math.pi / 12) * (Kh ** 2 + 1); c_h = (math.pi / 12) * (Kv ** 2 + 1)
    v_v = Kv ** 2 * r_h / n_h + r_v / n_v; v_h = Kh ** 2 * r_v / n_v + r_h / n_h
    pref_v = n_v * math.sqrt(v_v / c_v); pref_h = n_h * math.sqrt(v_h / c_h)
    width = (X_HALF[1] - X_HALF[0]) * math.sqrt(c_v * v_v)
    out = dict(machine=machine, n_v=n_v, n_h=n_h, beta_h=beta_h, beta_v=beta_v, **f, K_h=Kh, K_v=Kv, c_v=c_v, v_v=v_v, c_h=c_h, v_h=v_h,
               N_v_eff=(pref_v ** 2 / 3 if machine == "rbm" else pref_v ** 2 * math.pi / (12 * r_v)), N_h_eff=(pref_h ** 2 / 3 if machine == "rbm" else pref_h ** 2 * math.pi / (12 * r_h)),
               N_v_eff_formula=n_v * (1 + x / rho) / (1 + rho), N_h_eff_formula=n_h * (1 + rho / x) / (1 + 1 / rho),
               ratio_h_over_v=rho / x, chi_v_peak_static=G0 * pref_v, chi_h_peak_static=G0 * pref_h, chiabs_v_peak_static=GC_MAX * pref_v, chiabs_h_peak_static=GC_MAX * pref_h,
               width_g_connected_halfmax=width, X_scale=math.sqrt(c_v * v_v), prefactor_v=pref_v, prefactor_h=pref_h,
               N_harm=2 * n_v * n_h / (n_v + n_h), N_geom=math.sqrt(n_v * n_h), N_width=4 * n_v * n_h / (math.sqrt(n_v) + math.sqrt(n_h)) ** 2)
    out["geomean_peak_static"] = math.sqrt(out["chi_v_peak_static"] * out["chi_h_peak_static"])
    return out


def cmd_theory(a):
    rows = []
    for (m, nv, nh, bh, bv) in STATIC_SHAPES:
        rows.append(per_layer_law(m, nv, nh, bh, bv))
    for name, (nv, nh) in TRAIN_SHAPES.items():
        for m in ("rbm", "probit"):
            r = per_layer_law(m, nv, nh); r["series"] = name; rows.append(r)
    for (nv, nh) in [(500, 500), (500, 2000), (2000, 500), (1000, 1000), (2000, 2000), (4000, 4000), (250, 1000), (1000, 250), (100, 400), (400, 100), (200, 200)]:
        for m in ("rbm", "probit"):
            r = per_layer_law(m, nv, nh); r["series"] = "landed"; rows.append(r)
    # the training-protocol constant of the circuit's connected peak (0.245 sqrt(N_layer), notes 1.5 (ii)) and the RBM's (the (500, 500) row)
    base_rbm = per_layer_law("rbm", 500, 500)
    for r in rows:
        if r["machine"] == "rbm":
            r["chiabs_v_pred_training"] = 5.0 * r["prefactor_v"] / base_rbm["prefactor_v"]       # scaled to the landed (500, 500) RBM chiabs 5.0 (landed_peaks.md)
            r["chiabs_h_pred_training"] = r["chiabs_v_pred_training"] * r["ratio_h_over_v"]
        else:
            r["chiabs_v_pred_training"] = 0.245 * math.sqrt(r["N_v_eff"]); r["chiabs_h_pred_training"] = 0.245 * math.sqrt(r["N_h_eff"])
    jdump(dict(generated=utcnow(), G0=G0, GC_MAX=GC_MAX, X_STAR=X_STAR, X_HALF=X_HALF, rows=rows), ROOT / "predictions.json")
    L = ["| machine | N_v | N_h | beta_h, beta_v | rho | r_v, r_h | N_v,eff | N_h,eff | chi_h / chi_v | chi_v, chi_h static (X 0) | chiabs_v, chiabs_h static (X*) | width (g) | chiabs_v, chiabs_h training-protocol |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['machine']} | {r['n_v']} | {r['n_h']} | {r['beta_h']:.3g}, {r['beta_v']:.3g} | {r['rho']:.3f} | {r['r_v']:.3f}, {r['r_h']:.3f} | {r['N_v_eff']:.0f} | {r['N_h_eff']:.0f} | {r['ratio_h_over_v']:.3f} | "
                 f"{r['chi_v_peak_static']:.1f}, {r['chi_h_peak_static']:.1f} | {r['chiabs_v_peak_static']:.2f}, {r['chiabs_h_peak_static']:.2f} | {r['width_g_connected_halfmax']:.3f} | {r['chiabs_v_pred_training']:.2f}, {r['chiabs_h_pred_training']:.2f} |")
    (ROOT / "predictions.md").write_text("# Predictions of the per-layer laws (predictions.json; notes.md section 1)\n\n" + "\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------------
# the landed rows: both layers' first-transition peaks with the Bachtis estimator
# ---------------------------------------------------------------------------------------------------------------------
def _drivers():
    """Import the thread's drivers lazily (they pull torch); install the disorder driver's machinery (which installs the off-diagonal,
    Bachtis and collapse drivers' under it) so every dataset of the thread is registered, then move the roots to this task's."""
    from experiments import e4_rkm as base  # noqa: E402
    from experiments import e4_rkm_bachtis as B  # noqa: E402
    from experiments import e4_rkm_collapse as C  # noqa: E402
    from experiments import e4_rkm_disorder as Dz  # noqa: E402
    from experiments import e4_rkm_noneq as Q  # noqa: E402
    Dz.install()
    C.DATASETS.update(Q.NEW_DATASETS)
    C.DATASETS.setdefault("planted125", dict(kind="planted", n_v=125, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0))
    B.ROOT = ROOT; C.ROOT = ROOT; Dz.ROOT = ROOT; C.COORD = COORD
    return base, B, C, Dz, Q


def load_metrics(d):
    rows = list(csv.DictReader(open(Path(d) / "metrics.csv")))
    M = {k: np.array([float(r[k]) if r[k] not in ("", "nan", "None") else np.nan for r in rows]) for k in rows[0]}
    return M, jload(Path(d) / "config.json")


def row_state_at(M, i, n_v, n_h):
    """The chain state at checkpoint i: magnetizations in spin units along u1 and v1, the Binder ratios, the bias, the alignment."""
    g = lambda k: float(M[k][i]) if k in M and np.isfinite(M[k][i]) else float("nan")
    return dict(step=int(M["step"][i]), weff=g("weff_u1"), sv1=g("sv1"), align_u1=g("align_u1"), tau_v=g("tau_u1"), tau_h=g("tauh_u1"),
                m_mean_v=g("mmean_u1") * math.sqrt(n_v), m_abs_v=g("mabs_u1") * math.sqrt(n_v), binder_v=g("binder_u1"),
                m_mean_h=g("mmeanh_u1") * math.sqrt(n_h), m_abs_h=g("mabsh_u1") * math.sqrt(n_h), binder_h=g("binderh_u1"),
                chi_v=g("chi_u1") * n_v, chi_h=g("chih_u1") * n_h, chiabs_v=g("chiabs_u1") * n_v, chiabs_h=g("chiabsh_u1") * n_h,
                bias_norm=g("bias_norm"), bias_align=g("bias_align_mean"), live_edge=g("live_edge"))


def peaks_of_run(d, base, B):
    M, cfg = load_metrics(d)
    if "chih_u1" not in M or not np.isfinite(M["chi_u1"]).any():
        return None
    try:
        dep = base.departures(M, cfg)
        cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
        pf = B.peak_first(cur["u1"])
    except Exception:  # noqa: BLE001
        pf = None; cur = None; dep = {}
    n_v, n_h = cfg["n_v"], cfg["nh"]
    fin = np.isfinite(M["chi_u1"]); steps_chi = M["step"][fin]
    rec = dict(id=Path(d).name, dataset=cfg["dataset"], arm=cfg["arm"], n_v=n_v, n_h=n_h, N=math.sqrt(n_v * n_h), seed=cfg["seed"], tag=cfg.get("tag", ""),
               steps=int(M["step"][-1]), rate=cfg.get("rate"), chi_cadence_median=float(np.median(np.diff(steps_chi))) if steps_chi.size > 2 else float("nan"),
               n_chi=int(fin.sum()), sigma_q=cfg.get("sigma_q", 0.0), freeze_bias=cfg.get("freeze_bias", False))
    if pf:
        i_v = int(np.where(M["step"] == pf["step_at_peak"])[0][0])
        rec.update(peak_first=pf, state_at_v_peak=row_state_at(M, i_v, n_v, n_h))
        if "step_at_chih_peak" in pf:
            i_h = int(np.where(M["step"] == pf["step_at_chih_peak"])[0][0]); rec["state_at_h_peak"] = row_state_at(M, i_h, n_v, n_h)
        y = cur["u1"].get("chiabs_first"); yh = cur["u1"].get("chiabsh_first")
        if y is not None and np.isfinite(y).any():
            rec["chiabs_v_peak"] = float(np.nanmax(y)); rec["w_at_chiabs_v_peak"] = float(cur["u1"]["w"][int(np.nanargmax(y))]); rec["step_at_chiabs_v_peak"] = int(cur["u1"]["step"][int(np.nanargmax(y))])
        if yh is not None and np.isfinite(yh).any():
            rec["chiabs_h_peak"] = float(np.nanmax(yh)); rec["w_at_chiabs_h_peak"] = float(cur["u1"]["w"][int(np.nanargmax(yh))])
        w = cur["u1"]["step"]; ins = np.isfinite(cur["u1"]["chi_first"])
        rec["cadence_in_window"] = float(np.median(np.diff(w[ins]))) if ins.sum() > 2 else float("nan")
        # the slaving check (notes 1.1 eq. 2) at the visible peak: chi_h against (N_h / N_v) K_loc^2 chi_v with K_loc^2 read from the magnetizations
        s = rec["state_at_v_peak"]
        if s["m_abs_v"] > 0:
            rec["slaving_K2_from_mabs"] = (s["m_abs_h"] / s["m_abs_v"]) ** 2
            rec["slaving_pred_chi_h"] = (n_h / n_v) * rec["slaving_K2_from_mabs"] * s["chi_v"]
            rec["slaving_pred_chiabs_h"] = (n_h / n_v) * rec["slaving_K2_from_mabs"] * s["chiabs_v"]
    rec["departures"] = {str(b): v.get("step") for b, v in dep.items()} if dep else {}
    return rec


def landed_rows(roots=("offdiag", "bachtis", "noneq")):
    base, B, C, Dz, Q = _drivers()
    out = []
    for name in roots:
        for p in sorted((ROOTS[name] / "runs").glob("*/metrics.csv")):
            d = p.parent
            if any(t in d.name for t in ("bench", "smoke")) or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
                continue
            rec = peaks_of_run(d, base, B)
            if rec:
                rec["root"] = name; out.append(rec)
    return out


def gm(vals):
    v = [x for x in vals if x is not None and np.isfinite(x) and x > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def mean(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.mean(v)) if v else float("nan")


def peak_table(rows, title):
    groups = {}
    for r in rows:
        if not r.get("peak_first"):
            continue
        key = (r["arm"], r["n_v"], r["n_h"], r.get("root", "fss"), r.get("sigma_q", 0.0), r.get("freeze_bias", False))
        groups.setdefault(key, []).append(r)
    L = [f"# {title}", "",
         "| arm | N_v | N_h | root | n | cadence | chi_v peak | chi_h peak | chi_h / chi_v | chiabs_v | chiabs_h | chiabs_h / chiabs_v | slaving (N_h/N_v)(m_h/m_v)^2 | m_mean_v, m_abs_v at peak | Binder v | bias norm | align u1 | w at peak | step at peak |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(groups, key=lambda k: (k[0], k[1] * k[2], k[1], k[3])):
        g = groups[key]
        if key[4] or key[5]:
            continue
        pv = [r["peak_first"]["chi_peak"] for r in g]; ph = [r["peak_first"].get("chih_peak") for r in g]; st = [r["state_at_v_peak"] for r in g]
        cav = gm([r.get("chiabs_v_peak") for r in g]); cah = gm([r.get("chiabs_h_peak") for r in g])
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {len(g)} | {mean([r['cadence_in_window'] for r in g]):.0f} | {gm(pv):.1f} ({', '.join(f'{x:.1f}' for x in pv)}) | {gm(ph):.1f} | {gm(ph) / gm(pv):.2f} | "
                 f"{cav:.1f} | {cah:.1f} | {cah / cav:.2f} | {mean([(r['n_h'] / r['n_v']) * r.get('slaving_K2_from_mabs', float('nan')) for r in g]):.2f} | {mean([abs(s['m_mean_v']) for s in st]):.2f}, {mean([s['m_abs_v'] for s in st]):.2f} | {mean([s['binder_v'] for s in st]):.2f} | "
                 f"{mean([s['bias_norm'] for s in st]):.3f} | {mean([s['align_u1'] for s in st]):.2f} | {mean([r['peak_first']['w_at_peak'] for r in g]):.3f} | {mean([r['peak_first']['step_at_peak'] for r in g]):.0f} |")
    return "\n".join(L) + "\n"


def cmd_landed(a):
    rows = landed_rows(tuple(a.roots))
    jdump(dict(generated=utcnow(), n=len(rows), rows=rows), ROOT / "landed_peaks.json")
    T = peak_table(rows, "First-transition peaks of both layers on the landed rows (landed_peaks.json; geometric means over realizations, the circuit arm is `paper`)")
    (ROOT / "landed_peaks.md").write_text(T); print(T); print(len(rows), "rows ->", ROOT / "landed_peaks.json")


# ---------------------------------------------------------------------------------------------------------------------
# the static scans
# ---------------------------------------------------------------------------------------------------------------------
def planted_matrix(machine, n_v, n_h, lam, seed, mode2=0.0):
    """W = sigma Z + lam xi eta^T / sqrt(N_v N_h) with xi, eta +-1 patterns (lam is the planted singular value); numpy float64. With mode2 > 0 a second
    planted mode lam mode2 xi2 eta2^T / sqrt(N_v N_h) with independent patterns is added (task clln-e4-rkm-closure Part 3: the trained W near the first
    peak carries a second mode at about 0.75 of the first singular value)."""
    rng = np.random.default_rng(1234567 + seed)
    sigma = rbm_sigma(n_v, n_h) if machine == "rbm" else SIGMA0
    Z = rng.standard_normal((n_v, n_h)) * sigma
    xi = rng.choice([-1.0, 1.0], n_v); eta = rng.choice([-1.0, 1.0], n_h)
    W = Z + lam * np.outer(xi, eta) / math.sqrt(n_v * n_h)
    if mode2 > 0:
        xi2 = rng.choice([-1.0, 1.0], n_v); eta2 = rng.choice([-1.0, 1.0], n_h)
        W = W + lam * mode2 * np.outer(xi2, eta2) / math.sqrt(n_v * n_h)
    return W, xi, eta, sigma


def gains(machine, n_v, n_h, beta_h, beta_v):
    """The per-layer field gains g_h, g_v of the probit machine (rkm.ProbitRBM.set_betas) or 1 for the logistic RBM."""
    if machine == "rbm":
        return 1.0, 1.0
    c_h = n_v * SIGMA0 * math.sqrt(2 / math.pi); c_v = n_h * SIGMA0 * math.sqrt(2 / math.pi)
    return math.sqrt(beta_h * n_v) / c_h, math.sqrt(beta_v * n_h) / c_v


def weff_along(machine, W, u, g_h, g_v):
    """The bare two-sweep gain along u: sqrt(u^T J' J^T u), J = sqrt(2/pi) g_h W, J' = sqrt(2/pi) g_v W for the probit (the collapse scout's
    effective_coupling), J = J' = W for the logistic RBM."""
    if machine == "rbm":
        J = W; Jp = W
    else:
        J = math.sqrt(2 / math.pi) * g_h * W; Jp = math.sqrt(2 / math.pi) * g_v * W
    y = J.T @ u; return float(math.sqrt(max(float(u @ (Jp @ y)), 0.0)))


def bulk_edge_weff(machine, n_v, n_h, beta_h, beta_v, seed, mode2=0.0):
    """The realization's bulk edge: w_eff along the top left singular vector of the random matrix (lam 0). A planted target at or below it is a
    bulk direction, not a mode (task clln-e4-rkm-selfconsistent Part 3; the closure-2 scout's w 0.6 points). For the probit machines the ensemble
    value is sqrt(sqrt(beta_h beta_v)) (sqrt N_v + sqrt N_h) / (N_v N_h)^(1/4) (0.632 at ratio 1 and beta 0.1), returned as `formula`."""
    g_h, g_v = gains(machine, n_v, n_h, beta_h, beta_v)
    W, xi, eta, sigma = planted_matrix(machine, n_v, n_h, 0.0, seed, mode2)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    w = weff_along(machine, W, U[:, 0], g_h, g_v)
    formula = (math.sqrt(math.sqrt(beta_h * beta_v)) * (math.sqrt(n_v) + math.sqrt(n_h)) / (n_v * n_h) ** 0.25) if machine == "probit" else None
    return dict(weff_edge=w, sv_edge=float(S[0]), formula=formula, machine=machine, n_v=n_v, n_h=n_h, beta_h=beta_h, beta_v=beta_v, seed=seed)


def check_above_edge(machine, n_v, n_h, beta_h, beta_v, w_target, seed, mode2=0.0, where="matrix_at_weff"):
    """Refuse a planted target at or below the realization's bulk edge (the bisection would return lam 0 silently)."""
    edge = bulk_edge_weff(machine, n_v, n_h, beta_h, beta_v, seed, mode2)
    if not (w_target > edge["weff_edge"]):
        raise ValueError(f"{where}: the target w_eff {w_target:.4f} is at or below the bulk edge {edge['weff_edge']:.4f} of the realization "
                         f"({machine}, N_v {n_v}, N_h {n_h}, beta {beta_h:g} / {beta_v:g}, seed {seed}; the ensemble edge {edge['formula']}): a target there is a bulk "
                         f"direction, not a planted mode, and the bisection would return lam 0")
    return edge


def matrix_at_weff(machine, n_v, n_h, beta_h, beta_v, w_target, seed, mode2=0.0):
    """lam by bisection so that w_eff along u1 (the top left singular vector of W) equals w_target; refuses a target at or below the bulk edge."""
    check_above_edge(machine, n_v, n_h, beta_h, beta_v, w_target, seed, mode2)
    g_h, g_v = gains(machine, n_v, n_h, beta_h, beta_v)
    def at(lam):
        W, xi, eta, sigma = planted_matrix(machine, n_v, n_h, lam, seed, mode2)
        U, S, Vt = np.linalg.svd(W, full_matrices=False)
        return W, U[:, 0], Vt[0], xi, eta, sigma, weff_along(machine, W, U[:, 0], g_h, g_v), S
    lo, hi = 0.0, 50.0
    W, u, v, xi, eta, sigma, w, S = at(hi)
    assert w > w_target, (w, w_target)
    for _ in range(40):
        mid = 0.5 * (lo + hi); W, u, v, xi, eta, sigma, w, S = at(mid)
        if w < w_target:
            lo = mid
        else:
            hi = mid
    return dict(W=W, u1=u, v1=v, xi=xi, eta=eta, sigma=sigma, weff=w, lam=0.5 * (lo + hi), sv=S[:3].tolist(), g_h=g_h, g_v=g_v)


def sample_chi(machine, W, g_h, g_v, dirs_v, dirs_h, n_chains, n_sweeps, burn, start, gen, m0=0.68, xi=None, field_v=None):
    """Block-Gibbs chains on W (torch float32): returns the moments along dirs_v (visible) and dirs_h (hidden) over the kept sweeps, pooled over
    chains: chi = N var(m), chiabs = N (<m^2> - <|m|>^2), <m>, <|m|>, the Binder ratio, and the integrated autocorrelation time of m along the
    first direction. `start` is 'data' (chains at magnetization m0 along xi, the Bachtis protocol's data rows) or 'random'."""
    import torch
    from clln_edges import rkm
    Wt = torch.tensor(W, dtype=torch.float32); n_v, n_h = Wt.shape
    Dv = torch.tensor(dirs_v, dtype=torch.float32); Dh = torch.tensor(dirs_h, dtype=torch.float32)
    fv = torch.tensor(field_v, dtype=torch.float32) if field_v is not None else None
    if start == "data":
        p = 0.5 * (1 + m0)
        x = torch.tensor(xi, dtype=torch.float32)[None].repeat(n_chains, 1)
        flip = torch.rand((n_chains, n_v), generator=gen) > p
        x = torch.where(flip, -x, x)
    else:
        x = 2.0 * (torch.rand((n_chains, n_v), generator=gen) < 0.5).float() - 1.0
    mv = []; mh = []
    for t in range(n_sweeps):
        ah = x @ Wt
        if machine == "rbm":
            ph = torch.sigmoid(2 * ah)
        else:
            ph = 0.5 * (1 + torch.erf(g_h * ah / math.sqrt(2.0)))
        y = 2.0 * (torch.rand(ph.shape, generator=gen) < ph).float() - 1.0
        av = y @ Wt.T
        if fv is not None:
            av = av + fv[None]
        if machine == "rbm":
            pv = torch.sigmoid(2 * av)
        else:
            pv = 0.5 * (1 + torch.erf(g_v * av / math.sqrt(2.0)))
        x = 2.0 * (torch.rand(pv.shape, generator=gen) < pv).float() - 1.0
        if t >= burn:
            mv.append((x @ Dv) / math.sqrt(n_v)); mh.append((y @ Dh) / math.sqrt(n_h))
    Mv = torch.stack(mv).double().numpy(); Mh = torch.stack(mh).double().numpy()      # (T, B, k), spin units: m = u . s / sqrt(N)
    def moments(M, n):
        F = M.reshape(-1, M.shape[-1])
        m1 = F.mean(0); m2 = (F ** 2).mean(0); mabs = np.abs(F).mean(0); m4 = (F ** 4).mean(0)
        return dict(chi=(n * (m2 - m1 ** 2)).tolist(), chiabs=(n * (m2 - mabs ** 2)).tolist(), m_mean=m1.tolist(), m_abs=mabs.tolist(), binder=(m4 / np.maximum(m2 ** 2, 1e-30)).tolist(),
                    tau=float(rkm.integrated_autocorr(M[:, :, 0])))
    # the cross-correlation of the two layers' amplitudes along u1 / v1 (the same sweep: m_h after the hidden half step, m_v after the visible one
    # that follows it) and of the slaved residual m_h - K m_v with K the regression slope: one slow direction reads correlation near 1
    fv = Mv[:, :, 0].reshape(-1); fh = Mh[:, :, 0].reshape(-1)
    cv = np.cov(fv, fh); corr = float(cv[0, 1] / math.sqrt(cv[0, 0] * cv[1, 1] + 1e-300)); K = float(cv[0, 1] / (cv[0, 0] + 1e-300))
    resid_var = float(np.var(fh - K * fv))
    return dict(v=moments(Mv, n_v), h=moments(Mh, n_h), corr_vh=corr, K_regress=K, resid_var_times_nh=resid_var * n_h)


def parse_shape(name):
    m, rest = name.split("_", 1); sz, bh, bv = rest.split("_"); nv, nh = sz.split("x")
    return (m, int(nv), int(nh), float(bh), float(bv))


def cmd_static(a):
    import torch
    shapes = [s for s in STATIC_SHAPES if a.shapes is None or f"{s[0]}_{s[1]}x{s[2]}_{s[3]:g}_{s[4]:g}" in a.shapes]
    if a.shapes:
        shapes += [parse_shape(n) for n in a.shapes if n not in {f"{s[0]}_{s[1]}x{s[2]}_{s[3]:g}_{s[4]:g}" for s in STATIC_SHAPES}]
    out_dir = ROOT / "static"; out_dir.mkdir(parents=True, exist_ok=True)
    for (machine, n_v, n_h, bh, bv) in shapes:
        for seed in a.seeds:
            tag = f"{machine}_{n_v}x{n_h}_{bh:g}_{bv:g}_s{seed}" + (f"_{a.tag}" if a.tag else "")
            path = out_dir / f"{tag}.json"
            if path.exists() and not a.fresh:
                print("exists", tag); continue
            claim = out_dir / f"{tag}.claim"
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
            except FileExistsError:
                print("claimed", tag); continue
            t0 = time.time(); points = []
            law = per_layer_law(machine, n_v, n_h, bh, bv)
            for w in (a.weff or STATIC_WEFF):
                inst = matrix_at_weff(machine, n_v, n_h, bh, bv, w, seed, getattr(a, "mode2", 0.0))
                dirs_v = np.stack([inst["u1"], inst["xi"] / math.sqrt(n_v)], 1); dirs_h = np.stack([inst["v1"], inst["eta"] / math.sqrt(n_h)], 1)
                field = None
                if a.field > 0:
                    field = a.field * inst["xi"] / math.sqrt(n_v)      # a bias along xi of norm a.field (the landed rows' bias norm)
                rec = dict(weff=inst["weff"], lam=inst["lam"], sv=inst["sv"], align_u1_xi=float(abs(inst["u1"] @ inst["xi"]) / math.sqrt(n_v)), align_v1_eta=float(abs(inst["v1"] @ inst["eta"]) / math.sqrt(n_h)))
                for proto, (n_sw, burn, start) in dict(bachtis=(300, 75, "data"), stationary=(a.long_sweeps, a.long_sweeps // 3, "random")).items():
                    gen = torch.Generator().manual_seed(777 + seed * 13 + int(round(w * 1000)))
                    rec[proto] = sample_chi(machine, inst["W"], inst["g_h"], inst["g_v"], dirs_v, dirs_h, 128, n_sw, burn, start, gen, xi=inst["xi"], field_v=field)
                points.append(rec)
                print(f"{tag} w {w:.3f} ({inst['weff']:.3f}) bachtis chi_v {rec['bachtis']['v']['chi'][0]:.2f} chi_h {rec['bachtis']['h']['chi'][0]:.2f} chiabs {rec['bachtis']['v']['chiabs'][0]:.2f} {rec['bachtis']['h']['chiabs'][0]:.2f} | "
                      f"stat chi {rec['stationary']['v']['chi'][0]:.2f} {rec['stationary']['h']['chi'][0]:.2f} chiabs {rec['stationary']['v']['chiabs'][0]:.2f} {rec['stationary']['h']['chiabs'][0]:.2f} mabs {rec['stationary']['v']['m_abs'][0]:.3f} {time.time() - t0:.0f}s", flush=True)
            jdump(dict(machine=machine, n_v=n_v, n_h=n_h, beta_h=bh, beta_v=bv, seed=seed, field=a.field, mode2=getattr(a, "mode2", 0.0), long_sweeps=a.long_sweeps, law=law, points=points, seconds=time.time() - t0, generated=utcnow()), path)
            claim.unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# the training rows (the brief's series)
# ---------------------------------------------------------------------------------------------------------------------
def budget_law(arm):
    """log(step at peak) = a + b log N_v + c log N_h fitted on the landed RBM (or rbm_t) rows; the budget is 2.5x the prediction."""
    pts = LANDED_RBM_PEAK_STEPS if arm == "rbm_pcd" else LANDED_RBMT_PEAK_STEPS
    A = np.array([[1.0, math.log(nv), math.log(nh)] for (nv, nh) in pts]); y = np.array([math.log(s) for s in pts.values()])
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef


def predicted_peak_step(arm, n_v, n_h):
    c = budget_law(arm); return float(math.exp(c[0] + c[1] * math.log(n_v) + c[2] * math.log(n_h)))


def make_train_run(shape, arm, seed, chi_every=5, budget_factor=2.5, budget=None, tag="fss"):
    base, B, C, Dz, Q = _drivers()
    import torch  # noqa: F401
    n_v, n_h = TRAIN_SHAPES[shape]; ds = f"planted{n_v}"
    S = dict(B.SETTING); S["sizes"] = {ds: [n_h]}
    peak = predicted_peak_step(arm, n_v, n_h); budget = budget or int(min(12000, max(600, math.ceil(budget_factor * peak / 10) * 10)))
    S["chi_schedule"] = [(budget, chi_every)]; S["steps"] = S["steps_mnist"] = budget; S["chi_every"] = chi_every
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, n_h, ds, S)

    class Run(Dz.Run):
        def train(self):
            """The Bachtis loop with an early stop: once chi along u1 (first mode) has risen above 3x its base and fallen under half its running
            maximum, 60 more checkpoints are taken and the row ends (the first transition's window is closed; the budget is the cap)."""
            self.t0 = time.time()
            base.log(self.dir, f"start {self.id} N {self.N:.1f} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device} predicted_peak {peak:.0f}")
            r = self.checkpoint(0); chis = []; base_ = None; run_max = -np.inf; closing = None
            for step in range(1, self.steps + 1):
                self.update()
                if step % self.every == 0 or step == self.steps or self.chi_due(step):
                    r = self.checkpoint(step)
                    if self.chi_due(step) and np.isfinite(r.get("chi_u1", np.nan)):
                        chis.append(r["chi_u1"] * self.n_v)
                        if len(chis) == 5:
                            base_ = float(np.median(chis))
                        if base_ is not None:
                            run_max = max(run_max, chis[-1])
                            if closing is None and run_max > 3 * base_ and chis[-1] < 0.5 * run_max:
                                closing = step; base.log(self.dir, f"window closed at step {step} (max {run_max:.1f}, base {base_:.1f})")
                    if step % 500 == 0 or step == self.steps:
                        base.log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} align {r['align_u1']:.2f} weff1 {r['mode1_weff']:.3g} chi1 {r.get('chi_u1', float('nan')) * self.n_v:.3g} {time.time() - self.t0:.0f}s")
                        self.save()
                    if closing is not None and step >= closing + 60 * chi_every:
                        break
            self.save()
            base.log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")

    return Run(ds, arm, n_h, seed, "cpu", S, Dz.get_rates(), steps=budget, tag=tag, every=25)


def cmd_run(a):
    r = make_train_run(a.shape, a.arm, a.seed, chi_every=a.chi_every, budget=a.budget, tag=a.tag)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    rows = []
    for s in a.seeds:
        for shape in TRAIN_SHAPES:
            for arm in a.arms:
                rows.append(f"run {shape} {arm} {s}")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the nested Boltzmann families on the exact phase states
# ---------------------------------------------------------------------------------------------------------------------
def phase_states(chain):
    """pi_A (after the hidden half step) and pi_B (after the visible one) of a small chain, with the half-step kernels (log) and the state tables;
    the first lines of rkm_noneq.exact_stationary."""
    import torch
    from clln_edges import rkm_noneq as Q
    Sv = Q.all_states(chain.n_v); Sh = Q.all_states(chain.n_h)
    ah = chain.arg_h(Sv); lp_plus_h = chain.log_link(torch.ones_like(ah), ah); lp_minus_h = chain.log_link(-torch.ones_like(ah), ah)
    Hb = (Sh > 0).double(); logPh = lp_plus_h @ Hb.T + lp_minus_h @ (1 - Hb).T
    av = chain.arg_v(Sh); lp_plus_v = chain.log_link(torch.ones_like(av), av); lp_minus_v = chain.log_link(-torch.ones_like(av), av)
    Vb = (Sv > 0).double(); logPv = lp_plus_v @ Vb.T + lp_minus_v @ (1 - Vb).T          # (nh, nv): ln P(v | h)
    Ph = logPh.exp().numpy(); Pv = logPv.exp().numpy()
    if Ph.shape[0] <= Ph.shape[1]:
        pi_v = Q.stationary_of(Ph @ Pv); pi_h = pi_v @ Ph
    else:
        pi_h = Q.stationary_of(Pv @ Ph); pi_v = pi_h @ Pv
    piA = pi_v[:, None] * Ph; piB = (pi_h[:, None] * Pv).T
    return dict(Sv=Sv, Sh=Sh, piA=piA, piB=piB, pi_v=pi_v, pi_h=pi_h, logPh=logPh.numpy(), logPv=logPv.numpy().T)


def entropy(p):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -float(np.sum(p * np.log(np.where(p > 0, p, 1.0))))


def fit_family(pi, Sv, Sh, family, W_ref=None, iters=200):
    """Maximum-likelihood fit of p(v, h) = exp(E) / Z with E = v^T W' h + a v + b h [+ h^T J h] to the joint pi, by L-BFGS on the convex negative
    log-likelihood (log Z by enumeration of the joint). Families: 'one_temp' (W' = beta' W_ref), 'scales' (W' = diag(d_v) W_ref diag(d_h)),
    'full' (W' free), 'full_hh' (W' free plus a symmetric intra-hidden J), 'full_vv' (plus intra-visible). Returns the KL, the fitted entropy and
    the parameters."""
    import torch
    P = torch.tensor(pi, dtype=torch.float64); nv_, nh_ = Sv.shape[1], Sh.shape[1]
    Wr = torch.tensor(W_ref, dtype=torch.float64) if W_ref is not None else None
    a = torch.zeros(nv_, dtype=torch.float64, requires_grad=True); b = torch.zeros(nh_, dtype=torch.float64, requires_grad=True)
    params = [a, b]
    if family == "one_temp":
        beta = torch.ones(1, dtype=torch.float64, requires_grad=True); params.append(beta)
        Wf = lambda: beta * Wr
    elif family == "scales":
        dv = torch.ones(nv_, dtype=torch.float64, requires_grad=True); dh = torch.ones(nh_, dtype=torch.float64, requires_grad=True); params += [dv, dh]
        Wf = lambda: dv[:, None] * Wr * dh[None, :]
    else:
        W = (Wr.clone() if Wr is not None else torch.zeros(nv_, nh_, dtype=torch.float64)).requires_grad_(True); params.append(W)
        Wf = lambda: W
    Jh = Jv = None
    if family == "full_hh":
        Jh = torch.zeros(nh_, nh_, dtype=torch.float64, requires_grad=True); params.append(Jh)
    if family == "full_vv":
        Jv = torch.zeros(nv_, nv_, dtype=torch.float64, requires_grad=True); params.append(Jv)
    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=iters, tolerance_grad=1e-11, tolerance_change=1e-15, history_size=50, line_search_fn="strong_wolfe")

    def logp_table():
        E = (Sv @ Wf()) @ Sh.T + (Sv @ a)[:, None] + (Sh @ b)[None, :]
        if Jh is not None:
            Js = 0.5 * (Jh + Jh.T); Js = Js - torch.diag(torch.diag(Js)); E = E + ((Sh @ Js) * Sh).sum(1)[None, :]
        if Jv is not None:
            Js = 0.5 * (Jv + Jv.T); Js = Js - torch.diag(torch.diag(Js)); E = E + ((Sv @ Js) * Sv).sum(1)[:, None]
        return E - torch.logsumexp(E.reshape(-1), 0)

    def closure():
        opt.zero_grad()
        nll = -(P * logp_table()).sum()
        nll.backward(); return nll
    opt.step(closure)
    with torch.no_grad():
        lp = logp_table(); p = lp.exp()
        kl = float((P * (torch.log(torch.where(P > 0, P, torch.ones_like(P))) - lp)).sum())
        out = dict(kl=kl, H_fit=float(-(p * lp).sum()), a=a.detach().numpy().tolist(), b=b.detach().numpy().tolist())
        if family == "one_temp":
            out["beta"] = float(beta)
        if family == "scales":
            out["d_v"] = dv.detach().numpy().tolist(); out["d_h"] = dh.detach().numpy().tolist()
            out["d_v_std_over_mean"] = float(dv.std() / dv.mean()); out["d_h_std_over_mean"] = float(dh.std() / dh.mean()); out["d_v_mean"] = float(dv.mean()); out["d_h_mean"] = float(dh.mean())
        if family in ("full", "full_hh", "full_vv"):
            Wn = Wf().detach().numpy(); out["W_scale"] = float(np.abs(Wn).mean())
            if W_ref is not None:
                out["W_over_ref_lsq"] = float((Wn * W_ref).sum() / (W_ref * W_ref).sum()); out["W_resid_rel"] = float(np.linalg.norm(Wn - out["W_over_ref_lsq"] * W_ref) / np.linalg.norm(Wn))
        if Jh is not None:
            Js = 0.5 * (Jh + Jh.T).detach().numpy(); np.fill_diagonal(Js, 0); out["J_hh_rms"] = float(np.sqrt((Js ** 2).sum() / max(nh_ * (nh_ - 1), 1))); out["J_hh"] = Js.tolist()
        if Jv is not None:
            Js = 0.5 * (Jv + Jv.T).detach().numpy(); np.fill_diagonal(Js, 0); out["J_vv_rms"] = float(np.sqrt((Js ** 2).sum() / max(nv_ * (nv_ - 1), 1)))
    return out


def factorization_check(ps):
    """pi_B(v, h) = pi_h(h) P(v | h) exactly: ln pi_B - ln P(v | h) must not depend on v (its variance over v at fixed h, averaged over h, is the
    test); likewise pi_A against P(h | v)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        lB = np.log(ps["piB"]) - ps["logPv"]; lA = np.log(ps["piA"]) - ps["logPh"]
    return dict(B_var_over_v=float(np.nanmean(np.nanvar(lB, axis=0))), A_var_over_h=float(np.nanmean(np.nanvar(lA, axis=1))),
                B_range=float(np.nanmax(lB) - np.nanmin(lB)), A_range=float(np.nanmax(lA) - np.nanmin(lA)))


def cmd_fit(a):
    import torch
    from clln_edges import rkm_noneq as Q
    out_dir = ROOT / "fits"; out_dir.mkdir(parents=True, exist_ok=True)
    shapes = [tuple(int(x) for x in s.split("x")) for s in a.shapes]
    for seed in a.seeds:                                   # seed-major: seed 0 of every shape before seed 1 (the cut order)
        for (n_v, n_h) in shapes:
            path = out_dir / f"{n_v}x{n_h}_s{seed}.json"
            if path.exists() and not a.fresh:
                print("exists", path); continue
            claim = out_dir / f"{n_v}x{n_h}_s{seed}.claim"
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
            except FileExistsError:
                print("claimed", path); continue
            t0 = time.time(); rec = dict(n_v=n_v, n_h=n_h, seed=seed, points=[])
            for w in a.weff:
                from experiments import e4_rkm_noneq as Qd
                c, Wm, w_shared = Qd.set_shared_weff(n_v, n_h, w, seed)          # the non-equilibrium scout's instance at a shared w_eff (its part1_point)
                u1, v1 = Q.top_direction(Wm); mfam = Q.machine_family(Wm, n_v, n_h)
                pt = dict(w_target=w, c=c, weff_shared=w_shared, weff_circuit=Q.effective_coupling_circuit(mfam["circuit"], u1), machines={})
                for mname in a.machines:
                    ch = mfam[mname]
                    ps = phase_states(ch); Sv, Sh = ps["Sv"], ps["Sh"]
                    # the reference coupling of the one-temperature and scale families: the chain's own W in the logistic normalisation
                    # (2 beta_h W_rbm = L1 g_h W: the hidden conditional's linear coefficient; the geometric mean of the two layers' coefficients)
                    gh = float(ch.gain_h().mean()) if torch.is_tensor(ch.gain_h()) else float(ch.gain_h()); gv = float(ch.gain_v().mean()) if torch.is_tensor(ch.gain_v()) else float(ch.gain_v())
                    L1 = float(ch.L1)
                    W_ref = (0.5 * L1 * math.sqrt(gh * gv)) * ch.W.numpy()
                    m = dict(gain_h=gh, gain_v=gv, L1=L1, beta_lin_h=0.5 * L1 * gh, beta_lin_v=0.5 * L1 * gv, factorization=factorization_check(ps))
                    for pname, pi in (("B", ps["piB"]), ("A", ps["piA"]), ("avg", 0.5 * (ps["piA"] + ps["piB"]))):
                        H = entropy(pi); fits = {}
                        for fam in a.families:
                            if pname == "avg" and fam in ("full_hh", "full_vv"):
                                continue
                            f = fit_family(pi, Sv, Sh, fam, W_ref=W_ref, iters=a.iters)
                            fits[fam] = {k: v for k, v in f.items() if k not in ("a", "b", "d_v", "d_h", "J_hh")} | dict(kl_over_H=f["kl"] / H if H > 0 else float("nan"))
                            if fam == "scales":
                                fits[fam]["d_v"] = f["d_v"]; fits[fam]["d_h"] = f["d_h"]
                            if fam == "full_hh":
                                fits[fam]["J_hh"] = f["J_hh"]
                        m[f"fit_{pname}"] = dict(H=H, **fits)
                    m["tv_AB"] = 0.5 * float(np.abs(ps["piA"] - ps["piB"]).sum())
                    pt["machines"][mname] = m
                    print(f"{n_v}x{n_h} s{seed} w {w} {mname}: " + " ".join(f"{fam} {m['fit_B'][fam]['kl_over_H']:.2e}" for fam in a.families) + f" | avg one_temp {m['fit_avg']['one_temp']['kl_over_H']:.2e} full {m['fit_avg']['full']['kl_over_H']:.2e} | fact {m['factorization']['B_var_over_v']:.1e} {time.time() - t0:.0f}s", flush=True)
                rec["points"].append(pt)
            rec["seconds"] = time.time() - t0; rec["generated"] = utcnow()
            jdump(rec, path); claim.unlink(missing_ok=True)


def first_order_phi(chain0, eps_source_chain, ps0):
    """phi = (I - T0)^-1 s on the hidden states of the reversible chain chain0 (equal betas), with the source s(h') = E[Delta(v, h') | h'] under
    p0(v | h'), Delta the derivative of ln P_h(h' | v) with respect to the hidden temperature (notes.md eq. 10, logistic link)."""
    import torch
    Sv, Sh = ps0["Sv"], ps0["Sh"]
    W = chain0.W; bv = float(chain0.beta_v)
    U = (Sv @ W)                                                  # (nv, N_h): u_j(v) in the chain's units (the log-link argument is 2 beta u)
    # Delta(v, h') = sum_j u_j (h'_j - tanh(beta_v u_j)): d ln P(h' | v) / d beta_h with P(h = +1 | a) = sigmoid(2 beta a) = (1 + tanh(beta a)) / 2
    th = torch.tanh(bv * U)                                      # (nv, N_h)
    # p0(v | h') proportional to pi_B0(v, h') / pi_h0(h'): the equilibrium conditional, from the exact phase state at eps = 0
    piB = torch.tensor(ps0["piB"]); pvh = piB / piB.sum(0, keepdim=True)          # (nv, nh) columns normalised over v
    # s(h') = sum_j 2 u_j(v) h'_j - sum_j 2 u_j tanh(2 beta u_j), averaged over v | h'
    A = U @ Sh.T                                                 # (nv, nh): sum_j u_j(v) h'_j
    Bv = (U * th).sum(1)                                         # (nv,)
    src = (pvh * (A - Bv[:, None])).sum(0)                       # (nh,)
    T0 = torch.tensor(ps0["logPv"]).exp().T @ torch.tensor(ps0["logPh"]).exp() if False else None
    # T0(h -> h') = sum_v P_v(v | h) P_h(h' | v): (nh, nh)
    Pv = torch.tensor(ps0["logPv"]).exp()                        # (nv, nh): P(v | h)
    Ph = torch.tensor(ps0["logPh"]).exp()                        # (nv, nh): P(h' | v)
    T0 = Pv.T @ Ph                                               # (nh, nh)
    pi0 = torch.tensor(ps0["pi_h"])
    src = src - (pi0 @ src)                                      # zero mean under pi0 (it is, up to roundoff)
    M = torch.eye(T0.shape[0], dtype=torch.float64) - T0
    phi = torch.linalg.lstsq(M + pi0[None, :], src[:, None]).solution[:, 0]      # the pseudo-inverse with the gauge <phi>_pi0 = 0
    return phi.numpy(), src.numpy()


def cmd_perturb(a):
    """The first-order dressing against the exact hidden marginal on small LOGISTIC instances: pi_h(eps) = p_h^0 (1 + eps phi + O(eps^2)) for
    beta_h = beta_v + eps, with phi from first_order_phi; reports the relative residual |ln pi_h - ln p_h^0 - eps phi| / |eps phi| against eps,
    and the quadratic-in-h structure of phi against h^T W^T W h (cosine of their symmetric pairwise parts)."""
    import torch
    from clln_edges import rkm_noneq as Q
    from experiments import e4_rkm_noneq as Qd
    out = []
    for (n_v, n_h) in [tuple(int(x) for x in sh.split("x")) for sh in a.shapes]:
        for seed in a.seeds:
            for w in a.weff:
                c, Wm, w_shared = Qd.set_shared_weff(n_v, n_h, w, seed)
                sc = Q.rbm_scale(n_v, n_h, SIGMA0, BETA); Wr = Wm * sc
                ch0 = Q.LogisticChain(Wr, beta_h=1.0, beta_v=1.0); ps0 = phase_states(ch0)
                phi, src = first_order_phi(ch0, None, ps0)
                Sh = ps0["Sh"].numpy(); WtW = (Wr.T @ Wr).numpy(); np.fill_diagonal(WtW, 0)
                quad = ((Sh @ WtW) * Sh).sum(1); quad = quad - quad.mean()
                rec = dict(n_v=n_v, n_h=n_h, seed=seed, w_target=w, weff_shared=w_shared, cos_phi_WtW=float(phi @ quad / (np.linalg.norm(phi) * np.linalg.norm(quad) + 1e-300)), eps=[])
                for eps in a.eps:
                    ch = Q.LogisticChain(Wr, beta_h=1.0 + eps, beta_v=1.0); ps = phase_states(ch)
                    d = np.log(ps["pi_h"]) - np.log(ps0["pi_h"]); d = d - float(ps0["pi_h"] @ d)
                    pred = eps * phi
                    rec["eps"].append(dict(eps=eps, resid_rel=float(np.linalg.norm(d - pred) / np.linalg.norm(pred)), cos=float(d @ pred / (np.linalg.norm(d) * np.linalg.norm(pred))),
                                           slope=float(d @ phi / (phi @ phi)) / eps, kl_B_full_hh=None))
                out.append(rec)
                print(f"{n_v}x{n_h} s{seed} w {w}: cos(phi, h W^T W h) {rec['cos_phi_WtW']:.3f}; " + " ".join(f"eps {e['eps']}: resid {e['resid_rel']:.3f} slope {e['slope']:.3f}" for e in rec["eps"]), flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / "perturb.json")



# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def static_peaks(rec, proto, layer, key, idx=0):
    """The peak of key ('chi' or 'chiabs') of a layer along u1 / v1 (idx 0) or xi / eta (idx 1) over the w_eff scan: height, w at the peak and the
    half-maximum width in g = w_eff^2 (from the base at the lowest w to the peak, on both sides where the curve falls back)."""
    w = np.array([pt["weff"] for pt in rec["points"]]); y = np.array([pt[proto][layer][key][idx] for pt in rec["points"]])
    i = int(np.argmax(y)); base = float(y[0]); half = 0.5 * (base + y[i])
    g = w ** 2; above = np.where(y > half)[0]
    lo = g[above[0]] if above.size else np.nan; hi = g[above[-1]] if above.size else np.nan
    # interpolate the crossings linearly where the neighbours exist
    if above.size and above[0] > 0:
        j = above[0]; lo = g[j - 1] + (half - y[j - 1]) * (g[j] - g[j - 1]) / (y[j] - y[j - 1])
    if above.size and above[-1] < y.size - 1:
        j = above[-1]; hi = g[j] + (half - y[j]) * (g[j + 1] - g[j]) / (y[j + 1] - y[j])
    return dict(peak=float(y[i]), w_at_peak=float(w[i]), g_at_peak=float(g[i]), base=base, width_g=float(hi - lo) if np.isfinite(hi) and np.isfinite(lo) else float("nan"),
                closed=bool(above.size and above[-1] < y.size - 1))


def analyze_static():
    recs = [jload(p) for p in sorted((ROOT / "static").glob("*.json"))]
    pred = {(r["machine"], r["n_v"], r["n_h"], r["beta_h"], r["beta_v"]): r for r in jload(ROOT / "predictions.json")["rows"]}
    groups = {}
    for r in recs:
        groups.setdefault((r["machine"], r["n_v"], r["n_h"], r["beta_h"], r["beta_v"], r.get("field", 0.0)), []).append(r)
    rows = []
    for key in sorted(groups, key=lambda k: (k[0], k[3] / k[4], k[1] * k[2], k[1])):
        g = groups[key]; m, nv, nh, bh, bv, field = key; pr = pred.get((m, nv, nh, bh, bv), {})
        row = dict(machine=m, n_v=nv, n_h=nh, beta_h=bh, beta_v=bv, field=field, n=len(g), pred=pr)
        for proto in ("bachtis", "stationary"):
            for layer in ("v", "h"):
                for q in ("chi", "chiabs"):
                    pk = [static_peaks(r, proto, layer, q) for r in g]
                    row[f"{proto}_{q}_{layer}_peak"] = gm([p["peak"] for p in pk]); row[f"{proto}_{q}_{layer}_peak_values"] = [p["peak"] for p in pk]
                    row[f"{proto}_{q}_{layer}_width_g"] = mean([p["width_g"] for p in pk]); row[f"{proto}_{q}_{layer}_g_at_peak"] = mean([p["g_at_peak"] for p in pk])
            # the ratio chi_h / chi_v along the rise (paramagnetic part: the points with w below the chiabs peak) and at the peak
            rat_rise = []; rat_peak = []
            for r in g:
                pv = static_peaks(r, proto, "v", "chiabs"); w = np.array([pt["weff"] for pt in r["points"]])
                sel = w <= pv["w_at_peak"]
                cv = np.array([pt[proto]["v"]["chiabs"][0] for pt in r["points"]]); ch = np.array([pt[proto]["h"]["chiabs"][0] for pt in r["points"]])
                xv = np.array([pt[proto]["v"]["chi"][0] for pt in r["points"]]); xh = np.array([pt[proto]["h"]["chi"][0] for pt in r["points"]])
                rat_rise.append(float(np.median((xh[sel] - 1) / np.maximum(xv[sel] - 1, 1e-9)))) if sel.sum() else None
                i = int(np.argmax(cv)); rat_peak.append(float(ch[i] / cv[i]))
            row[f"{proto}_ratio_h_over_v_rise"] = mean(rat_rise); row[f"{proto}_ratio_h_over_v_at_chiabs_peak"] = mean(rat_peak)
        row["geomean_chiabs_stationary"] = math.sqrt(row["stationary_chiabs_v_peak"] * row["stationary_chiabs_h_peak"])
        rows.append(row)
    L = ["# Static scans (static/*.json): the connected peak chiabs of both layers and the full chi, both protocols; predictions.json beside (the zero-field static values)", "",
         "| machine | N_v | N_h | beta_h, beta_v | n | stationary chiabs_v peak (pred) | chiabs_h (pred) | ratio h/v at the peak (pred) | ratio h/v in the rise (pred) | geomean chiabs | width_g v, h (pred) | bachtis chiabs_v, chiabs_h | bachtis chi_v, chi_h peaks | stationary chi_v, chi_h at the chiabs peak g | g at chiabs peak |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        pr = r["pred"]
        L.append(f"| {r['machine']} | {r['n_v']} | {r['n_h']} | {r['beta_h']:g}, {r['beta_v']:g} | {r['n']} | {r['stationary_chiabs_v_peak']:.2f} ({pr.get('chiabs_v_peak_static', float('nan')):.2f}) | {r['stationary_chiabs_h_peak']:.2f} ({pr.get('chiabs_h_peak_static', float('nan')):.2f}) | "
                 f"{r['stationary_ratio_h_over_v_at_chiabs_peak']:.3f} ({pr.get('ratio_h_over_v', float('nan')):.3f}) | {r['stationary_ratio_h_over_v_rise']:.3f} ({pr.get('ratio_h_over_v', float('nan')):.3f}) | {r['geomean_chiabs_stationary']:.2f} | "
                 f"{r['stationary_chiabs_v_width_g']:.3f}, {r['stationary_chiabs_h_width_g']:.3f} ({pr.get('width_g_connected_halfmax', float('nan')):.3f}) | {r['bachtis_chiabs_v_peak']:.2f}, {r['bachtis_chiabs_h_peak']:.2f} | {r['bachtis_chi_v_peak']:.1f}, {r['bachtis_chi_h_peak']:.1f} | "
                 f"{r['stationary_chi_v_peak']:.1f}, {r['stationary_chi_h_peak']:.1f} | {r['stationary_chiabs_v_g_at_peak']:.3f} |")
    return rows, "\n".join(L) + "\n"


def analyze_training():
    base, B, C, Dz, Q = _drivers()
    rows = []
    for p in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        rec = peaks_of_run(d, base, B)
        if rec:
            rec["root"] = "fss"; rows.append(rec)
    # the landed rows of the same arms on the three shapes that complete the series
    landed = jload(ROOT / "landed_peaks.json")["rows"] if (ROOT / "landed_peaks.json").exists() else []
    keep = [r for r in landed if r["arm"] in ("rbm_pcd", "rbm_t") and (r["n_v"], r["n_h"]) in {(500, 500), (500, 2000), (2000, 500)} and r.get("peak_first") and not r.get("sigma_q")]
    pred = {(r["machine"], r["n_v"], r["n_h"]): r for r in jload(ROOT / "predictions.json")["rows"] if r["beta_h"] in (BETA, 1) and r["beta_v"] in (BETA, 1)}
    T = peak_table(rows + keep, "Training rows of the series (runs/*; the landed rows of the three shapes on main beside, root offdiag / bachtis / noneq)")
    # the series tables against the predictions
    L = ["", "## The series against the predictions (predictions.json chiabs_*_pred_training, scaled to the landed (500, 500) RBM row; the ratio r_h / r_v)", "",
         "| arm | N_v | N_h | n | chiabs_v (pred) | chiabs_h (pred) | chiabs_h / chiabs_v (pred r_h/r_v) | chi_h / chi_v | slaving (N_h/N_v)(m_h/m_v)^2 | chi_v | chi_h |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows + keep:
        groups.setdefault((r["arm"], r["n_v"], r["n_h"]), []).append(r)
    for key in sorted(groups, key=lambda k: (k[0], k[1] != 500, k[1], k[2])):
        g = groups[key]; m = "rbm" if key[0] == "rbm_pcd" else "probit"; pr = pred.get((m, key[1], key[2]), {})
        cav = gm([r.get("chiabs_v_peak") for r in g]); cah = gm([r.get("chiabs_h_peak") for r in g])
        pv = gm([r["peak_first"]["chi_peak"] for r in g]); ph = gm([r["peak_first"].get("chih_peak") for r in g])
        L.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(g)} | {cav:.2f} ({pr.get('chiabs_v_pred_training', float('nan')):.2f}) | {cah:.2f} ({pr.get('chiabs_h_pred_training', float('nan')):.2f}) | {cah / cav:.3f} ({pr.get('ratio_h_over_v', float('nan')):.3f}) | {ph / pv:.3f} | "
                 f"{mean([(r['n_h'] / r['n_v']) * r.get('slaving_K2_from_mabs', float('nan')) for r in g]):.3f} | {pv:.1f} | {ph:.1f} |")
    return rows, T + "\n".join(L) + "\n"


def analyze_fits():
    recs = [jload(p) for p in sorted((ROOT / "fits").glob("*.json"))]
    L = ["# Part 2 fits (fits/*.json): KL / H of the nested families to pi_B, pi_A and the average; the one-temperature beta' in units of the geometric-mean coupling, the per-node scale spreads, the intra-layer couplings", "",
         "| N_v | N_h | seed | w_eff shared | machine | H(pi_B) | F1 one temp | F2 scales | F3 full | F4 full+J_hh | F5 full+J_vv | pi_A: F3 | F4 | F5 | avg: F1 | F3 | beta' (beta_lin_h, beta_lin_v) | d_v, d_h spread | J_hh rms | TV(A,B) | factorization |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = []
    for rec in recs:
        for pt in rec["points"]:
            for mname, m in pt["machines"].items():
                fB, fA, fg = m["fit_B"], m["fit_A"], m["fit_avg"]
                def k(f, fam):
                    return f.get(fam, {}).get("kl_over_H", float("nan"))
                row = dict(n_v=rec["n_v"], n_h=rec["n_h"], seed=rec["seed"], w=pt["weff_shared"], machine=mname, H_B=fB["H"], B_F1=k(fB, "one_temp"), B_F2=k(fB, "scales"), B_F3=k(fB, "full"), B_F4=k(fB, "full_hh"), B_F5=k(fB, "full_vv"),
                           A_F3=k(fA, "full"), A_F4=k(fA, "full_hh"), A_F5=k(fA, "full_vv"), avg_F1=k(fg, "one_temp"), avg_F3=k(fg, "full"), beta1=fB.get("one_temp", {}).get("beta"), blh=m["beta_lin_h"], blv=m["beta_lin_v"],
                           dv=fB.get("scales", {}).get("d_v_std_over_mean"), dh=fB.get("scales", {}).get("d_h_std_over_mean"), Jhh=fB.get("full_hh", {}).get("J_hh_rms"), tv=m["tv_AB"], fact=m["factorization"]["B_var_over_v"])
                rows.append(row)
                L.append(f"| {row['n_v']} | {row['n_h']} | {row['seed']} | {row['w']:.3f} | {mname} | {row['H_B']:.2f} | {row['B_F1']:.2e} | {row['B_F2']:.2e} | {row['B_F3']:.2e} | {row['B_F4']:.2e} | {row['B_F5']:.2e} | {row['A_F3']:.2e} | {row['A_F4']:.2e} | {row['A_F5']:.2e} | {row['avg_F1']:.2e} | {row['avg_F3']:.2e} | "
                         f"{row['beta1']:.3f} ({row['blh']:.3g}, {row['blv']:.3g}) | {row['dv']:.3f}, {row['dh']:.3f} | {row['Jhh']:.4f} | {row['tv']:.3f} | {row['fact']:.0e} |")
    return rows, "\n".join(L) + "\n"


def cmd_analyze(a):
    out = {}
    if (ROOT / "static").exists() and list((ROOT / "static").glob("*.json")):
        rows, T = analyze_static(); out["static"] = rows; (ROOT / "tables_static.md").write_text(T); print(T)
    if (ROOT / "runs").exists():
        rows, T = analyze_training(); out["training"] = rows; (ROOT / "tables_training.md").write_text(T); print(T)
    if (ROOT / "fits").exists() and list((ROOT / "fits").glob("*.json")):
        rows, T = analyze_fits(); out["fits"] = rows; (ROOT / "tables_fits.md").write_text(T); print(T)
    jdump(dict(generated=utcnow(), **out), ROOT / "analysis.json")


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = ROOT / "figures"; fig_dir.mkdir(parents=True, exist_ok=True)
    A = jload(ROOT / "analysis.json")
    # figure 1: the static connected peaks of each layer against the layer's own size (probit) and against the harmonic mean (RBM)
    st = A.get("static", [])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for mach, col in (("probit", "C0"), ("rbm", "C3")):
        rows = [r for r in st if r["machine"] == mach and r["beta_h"] == r["beta_v"]]
        for layer, mk in (("v", "o"), ("h", "s")):
            N = [r["n_v"] if layer == "v" else r["n_h"] for r in rows]; y = [r[f"stationary_chiabs_{layer}_peak"] for r in rows]
            ax[0].plot(N, y, mk, color=col, label=f"{mach}, {layer}")
        if mach == "rbm":
            Nh = [r["pred"]["N_harm"] for r in rows]; y = [r["geomean_chiabs_stationary"] for r in rows]
            ax[1].plot(Nh, y, "D", color=col, label="rbm: sqrt(chiabs_v chiabs_h) against 2 N_v N_h / (N_v + N_h)")
            Ng = [r["pred"]["N_geom"] for r in rows]; ax[1].plot(Ng, y, "x", color="gray", label="the same against sqrt(N_v N_h)")
    Ns = np.array([100, 4000]); ax[0].plot(Ns, 0.32 * np.sqrt(Ns), "-", color="C0", lw=0.8, label="0.32 sqrt(N_layer)"); ax[0].plot(Ns, 0.393 * np.sqrt(Ns), ":", color="C0", lw=0.8, label="Landau 0.393 sqrt(N_layer)")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("the layer's own size N_layer"); ax[0].set_ylabel("connected peak chiabs (stationary)"); ax[0].legend(fontsize=7); ax[0].set_title("each layer's peak against its own size", fontsize=9)
    ax[1].plot(Ns, 0.21 * math.sqrt(3) * np.sqrt(Ns) * 0.8, "-", color="C3", lw=0.8, label="0.8 x Landau sqrt(3 N_harm) G_c")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("N"); ax[1].set_ylabel("geometric mean of the two peaks"); ax[1].legend(fontsize=7); ax[1].set_title("the RBM's peaks against the harmonic and the geometric mean", fontsize=9)
    rows = [r for r in st if r["machine"] == "probit" and r["n_v"] == 500 and r["n_h"] == 500]
    rho = [r["pred"]["rho"] for r in rows]; ax[2].plot(rho, [r["stationary_ratio_h_over_v_rise"] for r in rows], "o", label="measured, in the rise"); ax[2].plot(rho, [r["stationary_ratio_h_over_v_at_chiabs_peak"] for r in rows], "s", label="measured, at the peak")
    rr = np.array([0.4, 5]); ax[2].plot(rr, rr, "-", lw=0.8, color="gray", label="rho"); ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("gain ratio rho = sqrt(beta_h / beta_v) at N_v = N_h = 500"); ax[2].set_ylabel("chiabs_h / chiabs_v"); ax[2].legend(fontsize=7); ax[2].set_title("split-beta probit: the colder layer's share", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "static_peaks.png", dpi=130); plt.close(fig)
    # figure 2: the RBM training series against the predictions
    tr = A.get("training", []); pred = {(r["n_v"], r["n_h"]): r for r in jload(ROOT / "predictions.json")["rows"] if r["machine"] == "rbm"}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
    for k, (fixed, var) in enumerate((("n_v", "n_h"), ("n_h", "n_v"))):
        g = {}
        for r in tr:
            if r["arm"] == "rbm_pcd" and r[fixed] == 500 and r.get("chiabs_v_peak"):
                g.setdefault(r[var], []).append(r)
        xs = sorted(g)
        for layer, mk in (("v", "o"), ("h", "s")):
            ax[k].errorbar(xs, [gm([r[f"chiabs_{layer}_peak"] for r in g[x]]) for x in xs], yerr=[np.std([r[f"chiabs_{layer}_peak"] for r in g[x]]) for x in xs], fmt=mk, label=f"measured chiabs_{layer}")
            ax[k].plot(xs, [pred[(500, x) if fixed == "n_v" else (x, 500)][f"chiabs_{layer}_pred_training"] for x in xs], "--", lw=0.8, label=f"predicted (harmonic mean x r dressing), {layer}")
        ax[k].set_xscale("log"); ax[k].set_xlabel(f"{var} at {fixed} = 500"); ax[k].set_ylabel("connected peak (training rows)"); ax[k].legend(fontsize=7); ax[k].set_title("the ordinary RBM's series", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "rbm_series.png", dpi=130); plt.close(fig)
    # figure 3: the fits' KL ladder and the perturbative cosine
    fits = A.get("fits", [])
    if fits:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.4))
        for mach, col in (("circuit", "C0"), ("rbm_t", "C1"), ("rbm_2t", "C2")):
            rows = [r for r in fits if r["machine"] == mach and r["n_v"] == 16]
            if not rows:
                continue
            w = [r["w"] for r in rows]
            for fam, mk in (("B_F1", "x"), ("B_F2", "+"), ("B_F3", "o"), ("B_F4", "s"), ("B_F5", "^")):
                ax[0].plot(w, [max(r[fam], 1e-12) for r in rows], mk, color=col, ls="-", lw=0.5, label=f"{mach} {fam[2:]}" if fam in ("B_F3", "B_F4") else None)
        ax[0].set_yscale("log"); ax[0].set_xlabel("bare w_eff (shared)"); ax[0].set_ylabel("KL / H to pi_B"); ax[0].legend(fontsize=7); ax[0].set_title("(16, 4): F1 x, F2 +, F3 o, F4 (+J_hh) s, F5 (+J_vv) ^", fontsize=9)
        pb = jload(ROOT / "perturb.json")["rows"]
        for sh, mk in (((16, 4), "o"), ((12, 8), "s"), ((10, 10), "^")):
            rr = [r for r in pb if (r["n_v"], r["n_h"]) == sh]
            ax[1].plot([r["weff_shared"] for r in rr], [r["cos_phi_WtW"] for r in rr], mk, label=f"{sh}")
        ax[1].set_xlabel("bare w_eff"); ax[1].set_ylabel("cosine(phi, h^T W^T W h)"); ax[1].legend(fontsize=7); ax[1].set_title("the first-order dressing's W^T W content", fontsize=9)
        fig.tight_layout(); fig.savefig(fig_dir / "fits_ladder.png", dpi=130); plt.close(fig)
    print("figures ->", fig_dir)

# ---------------------------------------------------------------------------------------------------------------------
# declaration and coordination
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    if not (ROOT / "predictions.json").exists():
        cmd_theory(a)
    pred = jload(ROOT / "predictions.json")
    doc = dict(
        declared_at=utcnow(), task="clln-e4-fss-theory", base="main 1c45bb30; the theory scout's derivation results/e4_rkm_theory/derivation.md and the non-equilibrium scout's library clln_edges/rkm_noneq.py",
        question="Part 1: for each layer of the bipartite chain, the finite-size peak height and width of its susceptibility and the collapse variable, for the one-temperature RBM at unequal sizes and for the two-temperature machine at gain ratio rho; which size each layer's peak follows. Part 2: the best one-temperature description of the circuit's stationary state and what it cannot carry.",
        derivation="data/clln-e4-fss-theory/notes.md section 1 (written before this declaration): one slow mode with two slaved amplitudes (eq. 2), the per-layer prefactor N_l sqrt(v_l / c_l) with N_v,eff = N_v (1 + x / rho) / (1 + rho) (eq. 6), the harmonic-mean law of the one-temperature RBM with the dressing r_h / r_v (eq. 7), one width for both layers (eq. 8); the scaling function scaling_function.json",
        estimator="the Bachtis estimator of the thread: chi = N_layer var(m) along the top left and right singular vectors of W, chiabs = N_layer (<m^2> - <|m|>^2), 128 chains of 300 sweeps from data rows with burn-in 75 (B.Run.chi_and_tau); the first-transition window and peak by B.first_window / B.peak_first (e4_fss_theory.landed, peaks_of_run)",
        predictions_file="results/e4_fss_theory/predictions.json (one row per shape and machine: the effective sizes, the ratio chi_h / chi_v at g = 1, the zero-field static peaks of chi and chiabs on both layers, the width of the connected rise)",
        part1=dict(
            landed_check=dict(rows="results/e4_fss_theory/landed_peaks.json (173 rows of the off-diagonal, Bachtis and non-equilibrium roots, extracted 2026-10-28T04:50Z, BEFORE this declaration; the derivation was written with these rows in view, so they are a check of the laws' structure, not a held-out test)",
                              clauses=["ratio law: chi_h / chi_v at the visible peak equals (N_h / N_v) K_loc^2 within 15 percent on every landed shape and machine, K_loc^2 read as (m_abs_h / m_abs_v)^2 at the peak (the slaving column of landed_peaks.md); on the circuit and the matched RBM the ratio equals sqrt(N_h / N_v) within 10 percent",
                                       "own-size law on the circuit: chiabs_v / sqrt(N_v) and chiabs_h / sqrt(N_h) within 10 percent of one constant across every landed shape with N_layer >= 250 (measured 0.245)",
                                       "harmonic-mean law on the RBM: sqrt(chiabs_v chiabs_h) equal on the two swapped shapes (2000, 500) and (500, 2000) within 10 percent"]),
            static=dict(design="static planted-coupling scans (e4_fss_theory.py static): W = sigma Z + lam xi eta^T / sqrt(N_v N_h), lam set by bisection to 16 bare w_eff values from 0.70 to 1.55 along u1; the ordinary logistic RBM at sigma = 0.632 / (sqrt N_v + sqrt N_h) on 12 shapes (the swapped pair, the diagonal, the ratio-4 pair at N 500, and the brief's fixed-N_v 500 and fixed-N_h 500 series) and the probit machine at beta 0.1 on 4 shapes plus the split-beta probit at (500, 500) with (beta_h, beta_v) = (0.2, 0.05), (0.05, 0.2), (0.4, 0.025); zero bias; two protocols per point: the Bachtis chains (128 x 300 from data-like starts at m 0.68 along xi, burn 75) and long stationary chains (128 x 900 from random states, burn 300); 3 seeds of W_0 per shape; both layers along u1 / v1 and along xi / eta",
                        predictions=["probit (circuit-like, rho = sqrt x): chiabs_v,peak = 0.393 sqrt(N_v) and chiabs_h,peak = 0.393 sqrt(N_h) on the stationary protocol (predictions.json chiabs_*_peak_static), each within 15 percent; the ratio chiabs_h / chiabs_v = sqrt(N_h / N_v) within 10 percent at every point of the rise",
                                     "split-beta probit at (500, 500): chiabs_h / chiabs_v = rho = sqrt(beta_h / beta_v) = 2, 0.5, 4 within 15 percent through the rise; the peaks 0.393 sqrt(500 / rho) and 0.393 sqrt(500 rho): (6.2, 12.4), (12.4, 6.2), (4.4, 17.6)",
                                     "ordinary RBM: chiabs_h / chiabs_v = r_h / r_v (predictions.json ratio_h_over_v: 0.889 at (2000, 500), 1.125 at (500, 2000)) within 10 percent in the paramagnetic part of the rise and within 20 percent at the peak (the ordered-state saturation lowers the ratio at (2000, 500) toward 0.80); sqrt(chiabs_v chiabs_h) at the peak equal on (2000, 500) and (500, 2000) within 10 percent and equal to 0.210 sqrt(6) (r_v r_h)^(3/2) sqrt(N_v N_h / (N_v r_v^2 + N_h r_h^2)) within 20 percent (the diagonal (1000, 1000) 11.4, the swapped pair 10.4)",
                                     "the width of the connected rise (half maximum in bare w_eff^2) is the same for the two layers within 15 percent on every shape and machine; on the probit it follows 1 / sqrt(N_v) + 1 / sqrt(N_h) (predictions.json width_g_connected_halfmax, in g = w_eff^2: 0.173 at (500, 500), 0.122 at (1000, 1000), 0.130 on the swapped pair) within 25 percent",
                                     "the Bachtis protocol reads the connected peak within 25 percent of the stationary one at zero bias (the chains relax from m 0.68 in 75 sweeps at these sizes), so the protocol sets the constant through the bias, not through the start"],
                        cost="about 20 s per point per shape-seed at N 1000 (16 points, 2 protocols): 6 to 8 min per shape-seed, 19 shapes x 3 seeds about 6 to 8 lane-hours; the long protocol is cut first"),
            training=dict(design="the brief's series on the ordinary RBM (arm rbm_pcd, the disorder driver's Run under this root): N_v 500 with N_h 125, 250, 1000 and N_h 500 with N_v 125, 250, 1000 (the shapes (500, 500), (500, 2000), (2000, 500) are on main with 3 to 7 realizations), seeds 1, 2, 3, chi every 5 updates from the start, the row ending 300 updates after the first window closes (chi along u1 above 3x its base then under half its maximum) or at 2.5x the predicted peak step (predictions in the row's log); the rates and init of the thread (0.1x the collapse scout's sized rates, sigma_rbm 0.632 / (sqrt N_v + sqrt N_h))",
                          predictions=["the visible connected peak at fixed N_v 500 is NOT flat in N_h: chiabs_v follows 5.0 x prefactor_v / prefactor_v(500, 500) (predictions.json chiabs_v_pred_training: 3.4, 4.2, 5.0, 5.7, 6.1 at N_h 125, 250, 500, 1000, 2000) within 20 percent, i.e. it rises as the harmonic mean grows and the visible layer's bulk saturation grows; the hidden connected peak at fixed N_v 500 is chiabs_v times r_h / r_v (3.1, 4.0, 5.0, 6.0, 6.8) within 20 percent",
                                       "at fixed N_h 500 the hidden connected peak follows 5.0 x prefactor_h / prefactor_h(500, 500) (the mirror series: 3.4, 4.2, 5.0, 5.7, 6.1 at N_v 125 to 2000) within 20 percent, and the visible one chiabs_h times r_v / r_h (3.1, 4.0, 5.0, 6.0, 6.8)",
                                       "the ratio chi_h / chi_v at the peak equals (N_h / N_v) (m_abs_h / m_abs_v)^2 within 15 percent on every new row (the slaving identity), and lies within 20 percent of r_h / r_v (predictions.json)",
                                       "the brief's own hypothesis for the ordinary RBM (visible peak proportional to sqrt(N_v) and flat in N_h, hidden proportional to sqrt(N_h) and flat in N_v) FAILS: at fixed N_v 500 the visible peak changes by a factor 1.8 over N_h 125 to 2000 (the own-size law predicts a factor 1.0) and the hidden peak changes by 2.2 (own-size predicts 4.0)"],
                          cost="under 10 min per row at these sizes (the RBM's chi checkpoint 0.5 to 2 s, 200 to 600 checkpoints); 18 rows about 2 to 3 lane-hours; the rbm_t arm on the same shapes is the optional extension, cut first"),
            cut_order=["the rbm_t training arm", "the static long protocol (stationary chains)", "the static fixed-N_h series of the RBM (6 shapes)", "the third seed of every static shape", "Part 2's sampled rows"]),
        part2=dict(
            instances="the non-equilibrium scout's enumerable instances (shapes (4, 16), (8, 12), (10, 10), (12, 8), (16, 4), seeds 0 and 1, the planted W of rkm_noneq.planted_instance at the declared bare w_eff points 0 (the init), 0.8, 1.0, 1.2, 1.5) and the four machines on one W (circuit, rbm_t, rbm_2t, rbm)",
            families="nested maximum-likelihood fits (e4_fss_theory.py fit) to the exact phase states pi_B (after the visible update), pi_A (after the hidden update) and their average: F1 one temperature (W' = beta' W_ref, per-layer fields), F2 per-node scales (W' = diag(d_v) W_ref diag(d_h), the dressing D_h W D_v of the brief), F3 full bipartite W' (the non-equilibrium scout's fit), F4 full W' plus a symmetric intra-hidden coupling h^T J h, F5 full W' plus an intra-visible coupling; W_ref the chain's own W in the logistic normalisation with the geometric mean of the two layers' linear coefficients",
            exact_statement="pi_B(v, h) = pi_h(h) P(v | h) exactly (the visible half step samples the conditional): the phase state IS a one-temperature Boltzmann machine with the visible conditional's coupling beta_v W and a dressed intra-hidden energy E_h(h) = -ln pi_h(h) + sum_i ln 2 cosh(beta_v (W h)_i) + const; pi_A the mirror with beta_h W and a dressed visible energy. The factorization check (factorization_check) must read a variance under 1e-20 on every instance.",
            predictions=["F3's KL over H(pi_B) is the non-equilibrium scout's (1e-4 to 4e-3 on the circuit, part1_table.json), F1's is larger than F3's by a factor of at least 3 on every off-diagonal instance (the per-node normalisation of the circuit needs per-node scales), F2's lies between them",
                         "F4 (intra-hidden) lowers the KL to pi_B below F3's by a factor of at least 2 on the two-temperature machines (rbm_2t, rbm_t, circuit) off the diagonal, while F5 (intra-visible) lowers it by under 20 percent: the non-Boltzmann content of pi_B is in the hidden marginal; for pi_A the roles are reversed",
                         "the fitted one-temperature beta' of F1 on pi_B lies between beta_v and beta_h (in the logistic normalisation: between beta_lin_v and beta_lin_h of the chain) on every two-temperature instance, nearer beta_v",
                         "on the diagonal (10, 10) with rbm_2t (equal betas) F1 to F5 all read KL under 1e-9: the logistic one-temperature chain is Gibbs; rbm_t and the circuit keep a residual there (the probit and the normalisation), under 5e-4 of H",
                         "the KL of F2 relative to F3 grows with w_eff through the onset on the circuit (the ordered state needs more than per-node scales)"],
            perturbative="the dressing derived in notes.md section 2 (to be written before the fits are read): at first order in (beta_h - beta_v) the hidden marginal's deviation from the bipartite form is a hidden-hidden coupling through the visible layer proportional to W^T W (the induced next-nearest-neighbour term of the chain literature), compared with the fitted J_hh of F4 by the cosine between J_hh and W^T W (off-diagonal elements): predicted above 0.7 at the init and at w_eff 0.8",
            sampled="Part 2 on sampled N 200 to 500 rows (moment matching of F1 and F2 against chain moments) is last in the cut order"),
        compute=dict(cores="logical cores 28 and 29 from 08:00Z, two single-thread lanes, CUDA hidden; no GPU process", cut_order="Part 1 static (probit and split-beta first, the RBM swapped pair and diagonal next, the fixed-N_v series, then the fixed-N_h series), Part 1 training rows (fixed N_v first), Part 2 fits (shapes (16, 4), (4, 16), (10, 10) first), then the rbm_t training arm, then the sampled Part 2 rows",
                     pace="the replica's pace logged every 30 min (pace_log.txt, read-only)"),
        amendments=[])
    jdump(doc, ROOT / "declared.json"); print(json.dumps(doc, indent=1)[:3000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amendment", len(d["amendments"]))


def cmd_coord(a):
    doc = dict(agent="clln_edges_fss_theory_agent",
               task="clln-edges E4 (task clln-e4-fss-theory): per-layer finite-size scaling of the RKM cascade and the effective description of its stationary state; CPU only, two single-thread lanes on logical cores 28 and 29 (from 08:00Z, released by the mismatch scout), no GPU process",
               proc_pattern="e4_fss_theory.py", updated=utcnow(),
               using=dict(cpu_cores=int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
               granted_to_peer=dict(cpu_cores=32 - int(a.cpu), gpu_procs=8, note="cores 28 and 29 only; every other core and the card are the peers'"),
               requests_to_peer=[], marginal_utility="low: rows are minutes each; two lanes suffice")
    jdump(doc, COORD); print(json.dumps(doc))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("landed"); s.add_argument("--roots", nargs="+", default=["offdiag", "bachtis", "noneq"])
    s = sub.add_parser("theory")
    s = sub.add_parser("declare")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("static"); s.add_argument("--shapes", nargs="+", default=None); s.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2]); s.add_argument("--weff", nargs="+", type=float, default=None)
    s.add_argument("--long-sweeps", type=int, default=900); s.add_argument("--field", type=float, default=0.0); s.add_argument("--mode2", type=float, default=0.0); s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(TRAIN_SHAPES)); s.add_argument("--arm", default="rbm_pcd", choices=["rbm_pcd", "rbm_t"]); s.add_argument("--seed", type=int, default=1)
    s.add_argument("--chi-every", type=int, default=5); s.add_argument("--fresh", action="store_true"); s.add_argument("--budget", type=int, default=None); s.add_argument("--tag", default="fss")
    s = sub.add_parser("queue"); s.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3]); s.add_argument("--arms", nargs="+", default=["rbm_pcd"])
    s = sub.add_parser("fit"); s.add_argument("--shapes", nargs="+", default=["16x4", "4x16", "10x10", "12x8", "8x12"]); s.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    s.add_argument("--weff", nargs="+", type=float, default=[0.0, 0.8, 1.0, 1.2, 1.5]); s.add_argument("--machines", nargs="+", default=["circuit", "rbm_t", "rbm_2t", "rbm"])
    s.add_argument("--families", nargs="+", default=["one_temp", "scales", "full", "full_hh", "full_vv"]); s.add_argument("--fresh", action="store_true"); s.add_argument("--iters", type=int, default=200)
    s = sub.add_parser("coord"); s.add_argument("--cpu", type=int, default=0)
    s = sub.add_parser("analyze")
    s = sub.add_parser("figures")
    s = sub.add_parser("perturb"); s.add_argument("--shapes", nargs="+", default=["6x4", "8x6", "10x10"]); s.add_argument("--seeds", nargs="+", type=int, default=[0]); s.add_argument("--weff", nargs="+", type=float, default=[0.0, 0.8, 1.0, 1.2])
    s.add_argument("--eps", nargs="+", type=float, default=[0.02, 0.05, 0.1, 0.2, 0.4])
    a = p.parse_args(argv)
    import torch
    torch.set_num_threads(a.threads)
    {"landed": cmd_landed, "theory": cmd_theory, "declare": cmd_declare, "amend": cmd_amend, "static": cmd_static, "run": cmd_run, "queue": cmd_queue,
     "fit": cmd_fit, "coord": cmd_coord, "perturb": cmd_perturb, "analyze": cmd_analyze, "figures": cmd_figures}[a.cmd](a)


if __name__ == "__main__":
    main()
