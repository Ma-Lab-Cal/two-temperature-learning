"""Compact the logistic-noise runs (task e4-logistic) into papers/data/v8_logistic/, in the formats and key names of the probit files of
papers/data/v52/ (see papers/figures/v52/extract_data.py, the probit provenance), so a figure script switches by path.

Input: the work folder of code/run_all.sh (viz/ from experiments/e4viz_train.py, e4viz_scan.py, e4viz_sample.py run through
experiments/e4logviz.py; results/e4_general_2t/runs/*/metrics.csv). Run: python3 papers/data/v8_logistic/make_v8_logistic.py <work>
"""
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import theory_lg as T  # noqa: E402

WORK = Path(sys.argv[1])
VIZ = WORK / "viz"
OUT = HERE
V52 = HERE.parent / "v52"
SEEDS = (0, 1, 2)
DS = {"m14": ("mnist14", 196), "m28": ("mnist28", 784)}
Y = {"rbm_y0p25": 0.25, "rbm_y1": 1.0, "rbm_y4": 4.0}
COLS = (["step", "weff_u1", "mode0_weff", "mabs_u1", "mabsh_u1", "chiabs_u1", "chiabsh_u1", "sig_sigma", "sig_sigma_lin_cv", "sig_sigma_cv", "sig_dE_h",
         "flips_per_sweep", "bf_count", "bf_sv1", "bf_sv2", "bf_sv3", "e_tot", "q_v", "q_h", "sv1", "sv2", "sv3", "beta_lin_h", "beta_lin_v"]
        + [f"{k}_p{j}" for j in range(1, 4) for k in ("e", "chiabs", "chiabsh", "weff", "mv", "mh")])


def f5(x):
    return None if x is None or not math.isfinite(x) else float(f"{x:.6g}")


def load(shape, arm, seed, slow=False):
    """One run: the viz npz (checkpoints, U) and its metrics.csv rows at the chi checkpoints."""
    name = f"{shape}_{arm}_s{seed}" + ("_slow" if slow else "")
    p = VIZ / f"{name}_viz.npz"
    if not p.exists():
        return None
    z = np.load(p)
    run_dir = Path(str(z["run_dir"]))
    rows = [r for r in csv.DictReader(open(run_dir / "metrics.csv")) if r.get("chiabs_p1") not in (None, "")]
    cfg = json.load(open(run_dir / "config.json"))
    m = {c: np.array([float(r[c]) if r.get(c) not in (None, "", "nan") else np.nan for r in rows]) for c in COLS}
    st = z["steps"]
    assert np.array_equal(st, m["step"].astype(int)), name
    nv, nh = int(z["n_v"]), int(z["n_h"])
    ds = DS[shape.split("_")[0]][0]
    rid = f"{ds}_{arm}_nh{nh}_s{seed}" + ("_slow" if slow else "")
    return dict(name=name, rid=rid, m=m, U=z["U"], nv=nv, nh=nh, cfg=cfg, tau=cfg["general_2t"]["rho"], seed=seed, arm=arm,
                rate=cfg.get("rate"), steps=st)


def orient(U):
    """Display sign of each direction through training (as papers/figures/v52/extract_data.py)."""
    U = U.astype(float).copy()
    Tn, Kk = U.shape[:2]
    for k in range(Kk):
        f = U[-1, k]
        if k == 0:
            border = np.concatenate([f[0], f[-1], f[:, 0], f[:, -1]])
            s = -np.sign(border.mean() + 1e-12)
        else:
            r = f.ravel(); s = np.sign(r[np.argmax(np.abs(r))])
        U[-1, k] *= s
        for t in range(Tn - 2, -1, -1):
            if (U[t, k] * U[t + 1, k]).sum() < 0:
                U[t, k] *= -1
    return U


def meta_of(d):
    return dict(name=d["name"], dataset=DS[d["name"].split("_")[0]][0], arm=d["arm"], n_v=d["nv"], n_h=d["nh"], seed=d["seed"], tau=d["tau"],
                rate=d["rate"], law="logistic", kappa=math.sqrt(2 / math.pi),
                source="code/e4logviz.py train (experiments/e4viz_train.py on the logistic machine of code/e4log.py; the landed general-2t row, "
                       "branch scout/clln-e4-general-2t, + records)")


def two_seg(x, y, grid):
    best = None
    for xb in grid:
        A = np.stack([np.ones_like(x), np.minimum(x - xb, 0), np.maximum(x - xb, 0)], 1)
        c, *_ = np.linalg.lstsq(A, y, rcond=None); sse = float(((A @ c - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, xb, c)
    return best


def kink(d, col="sig_sigma"):
    """Breakpoint of the continuous two-segment fit of sigma / sigma_0 against mode0_weff (the window of e4-heat-theory grid_kink.py)."""
    w = d["m"]["mode0_weff"]; sig = d["m"][col]
    ok = np.isfinite(w) & np.isfinite(sig)
    w, sig = w[ok], sig[ok]
    yrel = sig / sig[:5].mean()
    i_end = int(np.argmax(yrel < 0.75)) if (yrel < 0.75).any() else len(w) - 1
    sel = np.arange(len(w)) <= i_end; sel &= w >= min(0.85, w[i_end] - 0.3)
    xs, ys = w[sel], yrel[sel]
    if xs.size < 8:
        return None
    sse, wb, c = two_seg(xs, ys, np.linspace(xs.min() + 0.02, xs.max() - 0.02, 400))
    return dict(kink=float(wb), slope_before=float(c[1]), slope_after=float(c[2]), n_points=int(xs.size))


def sl_logistic(V):
    return T.unit("logistic", 0.0, V)[2]


def sl_probit(V):
    return T.unit("probit", 0.0, V)[2]


def w_c(y, law):
    """Bulk-renormalized critical coupling 1 / sqrt(sl_h sl_v), sl = E f'(sqrt(V) z) of the unit-slope response at the nominal field variances
    V_h = 0.1 y, V_v = 0.1 / y (probit: ((1 + pi V_h / 2)(1 + pi V_v / 2))^(1/4), the paper's)."""
    sl = sl_logistic if law == "logistic" else sl_probit
    return 1.0 / math.sqrt(sl(0.1 * y) * sl(0.1 / y))


def main():
    runs = {}
    for shape, arms, slow in (("m14_h784", ("rbm_y1", "rbm_y0p25", "rbm_y4", "rbm_1t"), False), ("m14_h196", ("rbm_y1",), False),
                              ("m28_h196", ("rbm_y1", "rbm_1t"), False), ("m14_h784", ("rbm_y1",), True), ("m14_h196", ("rbm_y1",), True),
                              ("m14_h3136", ("rbm_y1",), True), ("m28_h196", ("rbm_y1",), True)):
        for arm in arms:
            for s in SEEDS:
                d = load(shape, arm, s, slow)
                if d is not None:
                    runs[d["rid"]] = d
    print("runs:", len(runs), sorted(runs))

    # ---- per-run compact records (all runs) -------------------------------------------------------------------------------------
    cdir = OUT / "curves"; cdir.mkdir(exist_ok=True)
    for rid, d in runs.items():
        with gzip.open(cdir / f"{rid}.csv.gz", "wt", newline="") as fh:
            w = csv.writer(fh); w.writerow(COLS)
            for i in range(len(d["steps"])):
                w.writerow([("" if not math.isfinite(d["m"][c][i]) else repr(float(d["m"][c][i]))) for c in COLS])
        json.dump(dict(meta_of(d), config=d["cfg"]), open(cdir / f"{rid}.config.json", "w"), indent=1, default=str)

    # ---- 1. general2t_curves.json (same keys as v52) ----------------------------------------------------------------------------------
    keep = {}
    for rid, d in sorted(runs.items()):
        m = d["m"]
        keep[rid] = dict(nv=d["nv"], nh=d["nh"], tau=d["tau"], arm=d["arm"], seed=d["seed"], step=[f5(x) for x in m["step"]],
                         weff=[f5(x) for x in m["mode0_weff"]], chiv=[f5(x) for x in m["chiabs_u1"] * d["nv"]], chih=[f5(x) for x in m["chiabsh_u1"] * d["nh"]])
    json.dump(dict(source="papers/data/v8_logistic/curves/<run>.csv.gz (logistic general-2t rows, code/e4log.py), columns step, weff (mode0_weff), "
                          "chiv (chiabs_u1 N_v), chih (chiabsh_u1 N_h); rows *_slow are at 0.1x the rate (1500 updates); 30000 updates (MNIST 14) or 3000 (MNIST 28) "
                          "where the probit landed rows ran 120000", runs=keep), open(OUT / "general2t_curves.json", "w"))

    # ---- 2. run_m14_<arm>[ _s<seed>].npz ---------------------------------------------------------------------------------------------
    for arm in ("rbm_y0p25", "rbm_y1", "rbm_y4", "rbm_1t"):
        for s in SEEDS:
            d = runs.get(f"mnist14_{arm}_nh784_s{s}")
            if d is None:
                continue
            m = d["m"]
            out = dict(steps=d["steps"].astype(np.float32), chiv=(m["chiabs_u1"] * d["nv"]).astype(np.float32), chih=(m["chiabsh_u1"] * d["nh"]).astype(np.float32),
                       w=m["mode0_weff"].astype(np.float32), Qlin=m["sig_sigma_lin_cv"].astype(np.float64), e=m["e_tot"].astype(np.float32),
                       qv=m["q_v"].astype(np.float32), qh=m["q_h"].astype(np.float32), meta=json.dumps(meta_of(d)))
            if arm == "rbm_y1":
                out["U1"] = orient(d["U"][:, :1])[:, 0].astype(np.float16)
            np.savez_compressed(OUT / (f"run_m14_{arm}.npz" if s == 0 else f"run_m14_{arm}_s{s}.npz"), **out)

    # ---- 3. scans and held-chain peaks (seed 0) ---------------------------------------------------------------------------------------
    for arm in ("rbm_y0p25", "rbm_y1", "rbm_y4"):
        p = VIZ / f"m14_h784_{arm}_s0_scan.npz"
        if p.exists():
            z = np.load(p)
            if arm == "rbm_y1":
                np.savez_compressed(OUT / f"scan_m14_{arm}.npz", **{k: z[k] for k in ("steps", "Lv", "Lh", "L", "H2", "edges_v", "edges_h")})
            else:
                np.savez_compressed(OUT / f"scan_m14_{arm}.npz", steps=z["steps"], L=z["L"])
        p = VIZ / f"m14_h784_{arm}_s0_peak_sample.npz"
        if p.exists():
            z = np.load(p); meta = json.loads(str(z["meta"]))
            Mv, Mh = z["Mv"].astype(float), z["Mh"].astype(float)
            if Mv.mean() < 0:
                Mv, Mh = -Mv, -Mh
            H, ev, eh = np.histogram2d(Mv.ravel(), Mh.ravel(), [np.linspace(-20, 20, 81), np.linspace(-28, 28, 113)])
            np.savez_compressed(OUT / f"peak_m14_{arm}.npz", H=H.astype(np.int32), edges_v=ev, edges_h=eh, meta=json.dumps(dict(meta, law="logistic")))

    # ---- 4. m28_peaks.json and swap_summary.json --------------------------------------------------------------------------------------
    def peak(d, layer):
        return float(np.nanmax(d["m"]["chiabs_u1" if layer == "v" else "chiabsh_u1"] * (d["nv"] if layer == "v" else d["nh"])))

    m28 = {}
    for arm in ("rbm_y1", "rbm_1t"):
        R = [runs.get(f"mnist28_{arm}_nh196_s{s}") for s in SEEDS]
        if R[0] is None:
            continue
        m28[arm] = dict(chiv=peak(R[0], "v"), chih=peak(R[0], "h"),
                        seeds=dict(chiv=[peak(r, "v") for r in R if r], chih=[peak(r, "h") for r in R if r]))
    json.dump(dict(source="papers/data/v8_logistic/curves/mnist28_<arm>_nh196_s0.csv.gz, max over training of chiabs_u1 * 784 and chiabsh_u1 * 196 "
                          "(seeds: the same for seeds 0, 1, 2)", runs=m28), open(OUT / "m28_peaks.json", "w"), indent=1)

    probit_swap = json.load(open(V52 / "swap_summary.json"))
    new, new_seeds = {}, {}
    for arm in ("rbm_y1", "rbm_1t", "rbm_y1_slow"):
        base, suf = (arm[:-5], "_slow") if arm.endswith("_slow") else (arm, "")
        per = []
        for s in SEEDS:
            a, b = runs.get(f"mnist14_{base}_nh784_s{s}{suf}"), runs.get(f"mnist28_{base}_nh196_s{s}{suf}")
            if a is None or b is None:
                continue
            per.append(dict(seed=s, chiv_14=peak(a, "v"), chiv_28=peak(b, "v"), ratio_v=peak(b, "v") / peak(a, "v"),
                            chih_14=peak(a, "h"), chih_28=peak(b, "h"), ratio_h=peak(b, "h") / peak(a, "h")))
        if not per:
            continue
        new[arm] = {k: v for k, v in per[0].items() if k != "seed"} if per[0]["seed"] == 0 else None
        lv = np.log([p["ratio_v"] for p in per]); lh = np.log([p["ratio_h"] for p in per])
        new_seeds[arm] = dict(per_seed=per, ratio_v_geo=float(np.exp(lv.mean())), ratio_h_geo=float(np.exp(lh.mean())),
                              log_se_v=float(lv.std(ddof=1) / math.sqrt(len(lv))) if len(lv) > 1 else None,
                              log_se_h=float(lh.std(ddof=1) / math.sqrt(len(lh))) if len(lh) > 1 else None)
    json.dump(dict(predictions=probit_swap["predictions"], new_runs=new, new_runs_seeds=new_seeds,
                   note="LOGISTIC machines (code/e4log.py). ratio = visible connected peak of (784, 196) over (196, 784). new_runs: seed 0, as the probit file; "
                        "new_runs_seeds: seeds 0 to 2 with the geometric-mean ratio. rbm_y1 and rbm_1t at the running example's rate, rbm_y1_slow at 0.1x "
                        "(1500 updates). The probit record_mnist and record_planted entries are probit records and are not repeated here."),
              open(OUT / "swap_summary.json", "w"), indent=1)

    # ---- 5. own size (196 visible with 196, 784, 3136 hidden, and the swap), slow protocol ---------------------------------------------
    own = {}
    for nv, nh, ds in ((196, 196, "mnist14"), (196, 784, "mnist14"), (196, 3136, "mnist14"), (784, 196, "mnist28")):
        R = [runs.get(f"{ds}_rbm_y1_nh{nh}_s{s}_slow") for s in SEEDS]
        R = [r for r in R if r is not None]
        if not R:
            continue
        cv = np.array([peak(r, "v") for r in R]); ch = np.array([peak(r, "h") for r in R])
        jw = [float(r["m"]["mode0_weff"][int(np.nanargmax(np.sqrt(r["m"]["chiabs_u1"] * r["m"]["chiabsh_u1"])))]) for r in R]
        own[f"slow|{nv}_{nh}|2t_logistic"] = dict(machine="2t_logistic", protocol="0.1x rate, 1500 updates, chi on the general-2t schedule", n_v=nv, n_h=nh,
                                                 tau=math.sqrt(nh / nv), chi_v=float(np.exp(np.log(cv).mean())), chi_h=float(np.exp(np.log(ch).mean())), n=len(R),
                                                 log_se_v=float(np.log(cv).std(ddof=1) / math.sqrt(len(R))) if len(R) > 1 else None,
                                                 log_se_h=float(np.log(ch).std(ddof=1) / math.sqrt(len(R))) if len(R) > 1 else None,
                                                 ratio=float(np.exp(np.log(ch / cv).mean())), ratio_per_seed=(ch / cv).tolist(),
                                                 chi_v_per_seed=cv.tolist(), chi_h_per_seed=ch.tolist(), w_at_peak=float(np.mean(jw)))
    json.dump(dict(source="papers/data/v8_logistic/curves/*_slow.csv.gz; chi = geometric mean over seeds of each run's max connected susceptibility",
                   machines=own), open(OUT / "own_size.json", "w"), indent=1)

    # ---- 6. heat_theory.json (closed LG theory, logistic law) ---------------------------------------------------------------------------
    th = {}
    rng = np.random.default_rng(0)
    lam2 = np.linalg.svd(rng.standard_normal((196, 784)), compute_uv=False) ** 2
    for arm, y in Y.items():
        d = runs.get(f"mnist14_{arm}_nh784_s0")
        if d is None:
            continue
        m = d["m"]; nv, nh = 196, 784
        bh, bv = math.sqrt(0.1 * y / nv), math.sqrt(0.1 / (y * nh))
        p0 = T.heat("logistic", bh, bv, lam2, nv, nh, kind="gauss")
        Q = m["sig_sigma_lin_cv"] / m["sig_sigma_lin_cv"][0]
        pts = []
        for i in range(0, len(d["steps"]), 3):
            qv, qh = float(max(m["q_v"][i], 0)), float(max(m["q_h"][i], 0))
            if qv > 0.995 or qh > 0.995:
                continue
            t = T.heat("logistic", bh, bv, lam2, nv, nh, q_v=qv, q_h=qh, kind="gauss", V0=(p0["V_h"], p0["V_v"]))
            pts.append(dict(step=float(d["steps"][i]), w=float(m["mode0_weff"][i]), e=float(m["e_tot"][i]), q_v=qv, q_h=qh, Q_sim=float(Q[i]), Q_theory=t["Q"] / p0["Q"]))
        sl_h, sl_v = T.unit("logistic", 0.0, p0["V_h"])[2], T.unit("logistic", 0.0, p0["V_v"])[2]
        th[arm] = dict(y=y, w_c=w_c(y, "logistic"), w_c_selfconsistent_V=1 / math.sqrt(sl_h * sl_v), w_c_probit=w_c(y, "probit"),
                       V_h=p0["V_h"], V_v=p0["V_v"], points=pts)
    json.dump(dict(source="code/theory_lg.py (e4-heat-theory), law LOGISTIC, at the measured q_v, q_h of papers/data/v8_logistic/run_m14_<arm>.npz; bulk = "
                          "singular values of a 196 x 784 standard normal matrix (seed 0) with beta_h = sqrt(0.1 y / N_v), beta_v = sqrt(0.1 / (y N_h)), Gaussian mode. "
                          "w_c = 1 / sqrt(sl_h sl_v), sl = E[1 - tanh^2(sqrt(V) z)] at the nominal V_h = 0.1 y, V_v = 0.1 / y (w_c_probit: the paper's probit value)",
                   runs=th), open(OUT / "heat_theory.json", "w"), indent=1)

    # ---- 7. key numbers -------------------------------------------------------------------------------------------------------------
    key = {}
    for arm in ("rbm_y1", "rbm_y0p25", "rbm_y4", "rbm_1t"):
        R = [runs.get(f"mnist14_{arm}_nh784_s{s}") for s in SEEDS]
        R = [r for r in R if r is not None]
        if not R:
            continue
        st = R[0]["steps"].astype(float)
        if not all(np.array_equal(r["steps"], R[0]["steps"]) for r in R):
            continue
        cv = np.array([r["m"]["chiabs_u1"] * r["nv"] for r in R]); ch = np.array([r["m"]["chiabsh_u1"] * r["nh"] for r in R])
        g = np.sqrt(cv.mean(0) * ch.mean(0)); ok = st >= 5
        ic = int(np.nanargmax(np.where(ok, g, -1)))
        pv = np.array([np.nanmax((r["m"]["chiabs_u1"] * r["nv"])[r["m"]["mode0_weff"] < 1.9]) for r in R])
        ph = np.array([np.nanmax((r["m"]["chiabsh_u1"] * r["nh"])[r["m"]["mode0_weff"] < 1.9]) for r in R])
        Q0 = np.array([r["m"]["sig_sigma_lin_cv"][0] for r in R])
        def Qat(t):
            return np.array([np.interp(t, st, r["m"]["sig_sigma_lin_cv"] / r["m"]["sig_sigma_lin_cv"][0]) for r in R])
        ke = []
        for r in R:
            e = r["m"]["e_tot"]; Qr = r["m"]["sig_sigma_lin_cv"] / r["m"]["sig_sigma_lin_cv"][0]
            i2 = int(np.argmax(e >= 0.2)) if np.any(e >= 0.2) else None
            ke.append(float((1 - Qr[i2]) / e[i2]) if i2 else float("nan"))
        kk = [kink(r) for r in R]
        y = Y.get(arm)
        if abs(Q0.mean()) < 1e-6:          # one temperature: no heat flows (sigma_lin ~ 1e-17), relative heat and k_e undefined
            Qat = lambda t: np.full(len(R), np.nan)
            ke = [float("nan")] * len(R); kk = [None] * len(R)
        key[arm] = dict(tau=R[0]["tau"], n_seeds=len(R), onset_update=float(st[ic]), onset_def="peak of the seed-mean sqrt(chi_v chi_h), updates >= 5",
                        peak_chi_v=pv.tolist(), peak_chi_h=ph.tolist(), peak_chi_v_mean=float(pv.mean()), peak_chi_h_mean=float(ph.mean()),
                        peak_ratio_h_over_v=float(ph.mean() / pv.mean()), heat0_nats_per_sweep=Q0.tolist(), heat0_mean=float(Q0.mean()),
                        heat_rel_1000=Qat(1000).tolist(), heat_rel_10000=Qat(10000).tolist(), heat_rel_30000=Qat(30000).tolist(),
                        heat_rel_1000_mean=float(Qat(1000).mean()), heat_rel_10000_mean=float(Qat(10000).mean()),
                        k_e=ke, k_e_mean=float(np.nanmean(ke)) if np.isfinite(ke).any() else None, kink=[k["kink"] if k else None for k in kk],
                        kink_mean=float(np.mean([k["kink"] for k in kk if k])) if any(k is not None for k in kk) else None,
                        w_c_logistic=w_c(y, "logistic") if y else None, w_c_probit=w_c(y, "probit") if y else None)
    def clean(x):
        if isinstance(x, float):
            return x if math.isfinite(x) else None
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        return x
    key = clean(key)
    json.dump(key, open(OUT / "key_numbers.json", "w"), indent=1)
    print(json.dumps({a: {k: v for k, v in d.items() if not isinstance(v, list)} for a, d in key.items()}, indent=1))
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk in ("chi_v", "chi_h", "ratio", "n")} for k, v in own.items()}, indent=1))
    print(json.dumps(new_seeds, indent=1)[:3000])


if __name__ == "__main__":
    main()
