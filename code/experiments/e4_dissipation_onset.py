"""Can a feature's onset during RKM training be detected from dissipation alone? (task clln-e4-dissipation-onset, results/e4_dissipation_onset/)

The detector reads ONE scalar dissipation series per checkpoint (the linearized entropy production sig_sigma_lin_cv = (beta_v - beta_h) Q, the
inter-layer heat flow in entropy units; the hidden layer's own heat sig_dE_h; the flips per sweep, the comparator bank's switching activity, as the
total-power proxy) against the training clock (x = log10(step + 10)); it never reads the weights, their singular pairs, overlaps or chi.

detect(): an online two-state reader built on the thread's continuous two-segment fit (e4_rkm_detector.two_segment_fit). ARMED: at every new
checkpoint fit two segments to the points since the segment start s (at most WINDOW decades back); ALARM when the slope change is negative with z <=
-Z for HOLD consecutive checkpoints, the after-slope is negative and the fall below the extrapolated before-trend at the current checkpoint is at least
DELTA of the initial level; the onset estimate is the fit's breakpoint. FALLING: the same fit from the breakpoint; the fall ENDS when the slope change
is positive with z >= Z for HOLD checkpoints (or the after-slope is no longer negative); s moves to that breakpoint and the reader re-arms.

score(): reference onsets from the overlaps and susceptibility, computed AFTER the detections: the basis-free count's onsets (n_modes_cvh first reaching
k, the twomode analysis's count_onsets), the first chi_u1 local peak (first local max of the 3-point smoothed series that exceeds half its row maximum)
and the mean-field crossing weff_u1 >= 1; alarms matched to references inside TOL decades.

Commands: declare, synth (the synthetic check), heldout (the held-out training rows through the landed drivers), score, tables, figures, coord.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(REPO / "experiments"))
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_dissipation_onset"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_dissipation_onset_agent.json")

# the declared detector parameters (fixed a priori, never tuned on the scored corpus)
Z = 3.0            # |z| of the slope change
HOLD = 2           # consecutive checkpoints
MIN_SEG = 4        # points per segment
DELTA = 0.02       # the fall below the extrapolated before-trend, relative to the initial level, at the alarm
WINDOW = 1.0       # decades of x the fit looks back at most
N_INIT = 5         # checkpoints averaged for the initial level
TOL = 0.2          # decades: an onset estimate within TOL of a reference matches it

READINGS = {"lin": "sig_sigma_lin_cv", "dEh": "sig_dE_h", "flips": "flips_per_sweep"}

CORPORA = ("e4_rkm_twomode", "e4_rkm_twomode_2", "e4_rkm_twomode_3", "e4_rkm_mnist_law", "e4_rkm_mnist_law_2", "e4_rkm_mnist_law_3",
           "e4_rkm_dissipation", "e4_rkm_detector", "e4_rkm_dissip_size")


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(o, p):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp"); tmp.write_text(json.dumps(o, indent=1, default=float)); os.replace(tmp, p)


def jload(p):
    return json.loads(Path(p).read_text())


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# the detector
# ---------------------------------------------------------------------------------------------------------------------
# copied from experiments/e4_rkm_detector.py two_segment_fit (Part AH; identical math, no torch import; the lstsq fallback dropped, n >= 2 min_pts + 1)
def two_segment_fit(x, y, min_pts=MIN_SEG):
    """NQ.two_segment_fit (the best continuous two-segment fit with the breakpoint on the grid of x) computed for every breakpoint at once from
    cumulative sums (the 3 x 3 normal equations per breakpoint, vectorized); the same breakpoint, slopes, residuals and standard error as the
    scout's lstsq version to roundoff (tested), 100x faster on the online detector's prefixes."""
    o = np.argsort(x); x = np.asarray(x, dtype=float)[o]; y = np.asarray(y, dtype=float)[o]; n = x.size
    if n < 2 * min_pts + 1:
        return None
    xm = x.mean(); xc = x - xm                                  # centred for conditioning (the breakpoint grid shifts with it)
    A1 = np.vstack([xc, np.ones(n)]).T; c1, r1, *_ = np.linalg.lstsq(A1, y, rcond=None); ss1 = float(((A1 @ c1 - y) ** 2).sum())
    ks = np.arange(min_pts, n - min_pts); xb = xc[ks]; m = n - ks
    Sx, Sxx, Sy, Sxy, Syy = xc.sum(), (xc * xc).sum(), y.sum(), (xc * y).sum(), (y * y).sum()
    csx = np.cumsum(xc[::-1])[::-1]; csxx = np.cumsum((xc * xc)[::-1])[::-1]; csy = np.cumsum(y[::-1])[::-1]; csxy = np.cumsum((xc * y)[::-1])[::-1]
    Sx_s, Sxx_s, Sy_s, Sxy_s = csx[ks], csxx[ks], csy[ks], csxy[ks]
    S1 = Sx - n * xb; S2 = Sxx - 2 * xb * Sx + n * xb ** 2; T1 = Sx_s - m * xb; T2 = Sxx_s - 2 * xb * Sx_s + m * xb ** 2
    Y0 = np.full(ks.size, Sy); Y1 = Sxy - xb * Sy; Y2 = Sxy_s - xb * Sy_s
    M = np.zeros((ks.size, 3, 3)); M[:, 0, 0] = n; M[:, 0, 1] = M[:, 1, 0] = S1; M[:, 0, 2] = M[:, 2, 0] = T1; M[:, 1, 1] = S2; M[:, 1, 2] = M[:, 2, 1] = T2; M[:, 2, 2] = T2
    rhs = np.stack([Y0, Y1, Y2], 1)
    try:
        cc = np.linalg.solve(M, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return None
    ss = Syy - (cc * rhs).sum(1); ss = np.where(np.isfinite(ss), ss, np.inf)
    j = int(np.argmin(ss)); k = int(ks[j]); c = cc[j]; ssb = float(max(ss[j], 0.0))
    dof = max(n - 3, 1); s2 = ssb / dof
    try:
        cov = s2 * np.linalg.inv(M[j]); se_change = math.sqrt(max(cov[2, 2], 0.0))
    except np.linalg.LinAlgError:
        se_change = float("nan")
    F = ((ss1 - ssb) / 2) / s2 if s2 > 0 else float("inf")
    return dict(breakpoint=float(x[k]), slope_before=float(c[1]), slope_after=float(c[1] + c[2]), slope_change=float(c[2]), slope_change_se=se_change,
                z_change=float(c[2] / se_change) if se_change > 0 else float("nan"), ss_two=ssb, ss_one=ss1, F=float(F), n=int(n))


def detect(x, y, z_thr=Z, hold=HOLD, delta=DELTA, window=WINDOW, min_seg=MIN_SEG):
    """x increasing, y the reading relative to its initial level. Returns the alarms [{alarm_index, alarm_x, onset_x, end_x, z, slope_before,
    slope_after, fall}] and the trace of states. Only y up to the current checkpoint is ever used (online)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = x.size
    alarms = []; state = "armed"; s = 0; run = 0; cur = None
    for k in range(n):
        lo = s
        while lo < k and x[k] - x[lo] > window:
            lo += 1
        if k - lo + 1 < 2 * min_seg + 1:
            continue
        f = two_segment_fit(x[lo: k + 1], y[lo: k + 1], min_pts=min_seg)
        if f is None or not np.isfinite(f["z_change"]):
            run = 0; continue
        if state == "armed":
            xb = f["breakpoint"]
            fall = f["slope_change"] * (x[k] - xb)              # the departure below the before-trend at x[k] (the fit is continuous)
            ok = f["z_change"] <= -z_thr and f["slope_after"] < 0 and -fall >= delta
            run = run + 1 if ok else 0
            if run >= hold:
                cur = dict(alarm_index=int(k), alarm_x=float(x[k]), onset_x=float(xb), z=float(f["z_change"]), slope_before=float(f["slope_before"]),
                           slope_after=float(f["slope_after"]), fall=float(-fall), end_x=None)
                alarms.append(cur); state = "falling"; run = 0
                s = int(np.searchsorted(x, xb))
        else:
            ok = (f["z_change"] >= z_thr and f["slope_change"] > 0) or f["slope_after"] >= 0
            run = run + 1 if ok else 0
            if run >= hold:
                xb = f["breakpoint"] if f["z_change"] >= z_thr else float(x[k])
                cur["end_x"] = float(xb); state = "armed"; run = 0
                s = int(np.searchsorted(x, xb))
    return alarms


def rel_series(y):
    y = np.asarray(y, float)
    y0 = float(np.nanmean(y[:N_INIT]))
    return y / abs(y0) if y0 else y


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def load_metrics(d):
    rows = list(csv.DictReader(open(Path(d) / "metrics.csv")))
    return {k: np.array([float(r[k]) if r.get(k) not in ("", None) else np.nan for r in rows]) for k in rows[0]}


def row_class(cfg):
    nv, nh = cfg["n_v"], cfg.get("nh", cfg.get("n_h")); arm = cfg.get("arm", "")
    # amendment 1 (2026-11-16): rbm_t is the temperature-matched (two-temperature) probit RBM, rbm_1t the ONE-temperature control of Part AF, surr
    # the circuit trained by the RBM-likelihood surrogate rule (Part V); the declaration had lumped the three as "matched RBMs"
    kind = "circuit" if arm.startswith("paper") else {"rbm_t": "matched_rbm", "rbm_1t": "one_temp_rbm"}.get(arm, "control_" + arm)
    if arm == "paper_mf":
        kind = "circuit_pinned_visible"
    return dict(kind=kind, diagonal=bool(nv == nh), ratio=float(nh / nv))


def corpus_rows(corpora=CORPORA, extra_roots=()):
    out = []
    for c in corpora:
        for p in sorted((REPO / "results" / c / "runs").glob("*/metrics.csv")):
            d = p.parent
            if any(t in d.name for t in ("pilot", "bench", "smoke")):
                continue
            lg = d / "log.txt"
            if not lg.exists() or "done" not in lg.read_text():
                continue
            out.append((c, d))
    for r in extra_roots:
        for p in sorted(Path(r).glob("*/metrics.csv")):
            d = p.parent
            if (d / "log.txt").exists() and "done" in (d / "log.txt").read_text():
                out.append(("heldout", d))
    return out


def row_detections(d):
    M = load_metrics(d); cfg = jload(Path(d) / "config.json")
    fin = np.isfinite(M["sig_sigma_lin_cv"])
    st = M["step"][fin]; x = np.log10(st + 10.0)
    det = {}
    for name, col in READINGS.items():
        if col not in M or not np.isfinite(M[col][fin]).all():
            continue
        y = M[col][fin]
        y = -y if (name == "dEh" and np.nanmean(y[:N_INIT]) < 0) else y        # orient the hidden heat positive at the init
        yr = rel_series(y)
        det[name] = dict(alarms=detect(x, yr), y0=float(np.nanmean(y[:N_INIT])), y_end_rel=float(yr[-1]))
    return dict(x=x, step=st, det=det, cfg=cfg, M=M, fin=fin)


# ---------------------------------------------------------------------------------------------------------------------
# references (read only by score, after the detections)
# ---------------------------------------------------------------------------------------------------------------------
def smooth3(y):
    y = np.asarray(y, float); k = np.convolve(y, np.ones(3) / 3.0, mode="same"); k[0] = y[0]; k[-1] = y[-1]; return k


def references(M, fin, cfg):
    st = M["step"][fin]; ref = {}
    if "n_modes_cvh" in M and np.isfinite(M["n_modes_cvh"][fin]).all():
        cnt = M["n_modes_cvh"][fin].astype(int)
        ref["count"] = [int(st[int(np.argmax(cnt >= k))]) for k in range(1, int(cnt.max()) + 1)]
    if "chi_u1" in M:
        chi = smooth3(M["chi_u1"][fin]); top = np.nanmax(chi); pk = None
        for i in range(1, chi.size - 1):
            if chi[i] >= chi[i - 1] and chi[i] >= chi[i + 1] and chi[i] >= 0.5 * top:
                pk = i; break
        ref["chi_peak"] = int(st[pk]) if pk is not None else None
    if "weff_u1" in M:
        w = M["weff_u1"][fin]
        ref["weff1"] = int(st[int(np.argmax(w >= 1.0))]) if (w >= 1.0).any() else None
        ref["weff_init"] = float(w[0]); ref["weff_end"] = float(w[-1])
    return ref


def match(alarms, refs_x, complete):
    """Greedy in reference order: the earliest unmatched alarm whose onset estimate lies within TOL of the reference. Unmatched alarms before the last
    reference + TOL are false alarms; after it they are false alarms when the reference list is complete, else unreferenced."""
    used = set(); hits = []
    for r in refs_x:
        j = next((i for i, a in enumerate(alarms) if i not in used and abs(a["onset_x"] - r) <= TOL), None)
        if j is None:
            hits.append(dict(ref_x=r, hit=False))
        else:
            used.add(j); a = alarms[j]
            hits.append(dict(ref_x=r, hit=True, onset_err=a["onset_x"] - r, latency=a["alarm_x"] - r))
    last = max(refs_x) if refs_x else -np.inf
    fa = [a for i, a in enumerate(alarms) if i not in used and (complete or a["onset_x"] <= last + TOL)]
    un = [a for i, a in enumerate(alarms) if i not in used and not (complete or a["onset_x"] <= last + TOL)]
    return hits, fa, un


# ---------------------------------------------------------------------------------------------------------------------
# held-out training rows (new seeds through the landed drivers, written under this task's root)
# ---------------------------------------------------------------------------------------------------------------------
HELDOUT = [("tm", "fashion14_h784", "paper_b20", 3), ("tm", "fashion14_h784", "paper_b20", 4), ("tm", "fashion14_h49", "paper_b20", 3),
           ("pl", "n200_a", "paper", 5), ("pl", "n200_b", "paper", 5), ("pl", "n200_a", "paper", 6), ("pl", "n200_b", "paper", 6)]


def heldout_root(kind):
    return ROOT / ("heldout_tm" if kind == "tm" else "heldout_pl")


def cmd_heldout(a):
    kind, shape, arm, seed = a.kind, a.shape, a.arm, a.seed
    if kind == "tm":
        from experiments import e4_rkm_twomode as TM
        from experiments import e4_rkm_twomode_2 as T2
        T2.ROOT = heldout_root(kind); T2.install()
        (T2.ROOT / "data").mkdir(parents=True, exist_ok=True)
        ds = shape.split("_h")[0]; src = T2.LANDED / "data" / f"{ds}.npz"; dst = T2.ROOT / "data" / f"{ds}.npz"
        if not dst.exists():
            import shutil
            shutil.copy2(src, dst)
        r = TM.make_run(shape, arm, seed, steps=100000, tag="bias")
    else:
        from experiments import e4_rkm_dissipation as DS
        DS.ROOT = heldout_root(kind); DS.install()
        r = DS.make_run(shape, arm, seed)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    print("heldout", r.id, "data", sha256(dst) if kind == "tm" else "rebuilt", flush=True)
    r.train()


# ---------------------------------------------------------------------------------------------------------------------
# synthetic check of the detector (no training record read)
# ---------------------------------------------------------------------------------------------------------------------
def synth_x():
    return np.log10(np.r_[np.arange(0, 1000, 20), np.arange(1000, 10000, 100), np.arange(10000, 50000, 500), np.arange(50000, 100001, 1250)] + 10.0)


def cmd_synth(a):
    rng = np.random.default_rng(20261115); x = synth_x(); out = dict(generated=utcnow(), cases=[])
    for spacing in (0.2, 0.3, 0.4, 0.5):
        for noise in (0.002, 0.005, 0.01, 0.02):
            ons = [3.0, 3.0 + spacing, 3.0 + 2 * spacing]; hits = 0; fa = 0; errs = []; lat = []; nulls = 0
            for rep in range(a.reps):
                y = np.ones_like(x)
                for o in ons:
                    y -= 0.12 * np.clip((x - o) / 0.2, 0, 1)
                y *= 1 + noise * rng.standard_normal(x.size)
                h, f, _ = match(detect(x, y), ons, True); hits += sum(r["hit"] for r in h); fa += len(f)
                errs += [r["onset_err"] for r in h if r["hit"]]; lat += [r["latency"] for r in h if r["hit"]]
                yn = (1 + 0.02 * (x - x[0])) * (1 + noise * rng.standard_normal(x.size)); nulls += len(detect(x, yn))
            out["cases"].append(dict(spacing=spacing, noise=noise, reps=a.reps, hit_rate=hits / (3 * a.reps), fa_per_row=fa / a.reps, null_alarms_per_row=nulls / a.reps,
                                     onset_err_med=float(np.median(errs)) if errs else None, latency_med=float(np.median(lat)) if lat else None))
            print(json.dumps(out["cases"][-1]))
    jdump(out, ROOT / "synth.json")


# ---------------------------------------------------------------------------------------------------------------------
# scoring (references read here only)
# ---------------------------------------------------------------------------------------------------------------------
def score_row(corpus, d):
    R = row_detections(d); cfg = R["cfg"]; cls = row_class(cfg); x = R["x"]
    ref = references(R["M"], R["fin"], cfg)
    lx = lambda s: float(np.log10(s + 10.0))
    if "count" in ref:
        prim = dict(kind="count", steps=ref["count"], complete=True)
    elif ref.get("chi_peak") is not None:
        prim = dict(kind="chi_peak", steps=[ref["chi_peak"]], complete=False)
    elif ref.get("weff1") is not None:
        prim = dict(kind="weff1", steps=[ref["weff1"]], complete=False)
    else:
        prim = dict(kind="none", steps=[], complete=True)
    rx = [lx(s) for s in prim["steps"]]
    out = dict(corpus=corpus, id=d.name, path=str(d.relative_to(REPO)) if str(d).startswith(str(REPO)) else str(d), n_v=cfg["n_v"], n_h=cfg.get("nh", cfg.get("n_h")),
               arm=cfg.get("arm"), dataset=cfg.get("dataset"), seed=cfg.get("seed"), last_step=int(R["step"][-1]), n_checkpoints=int(x.size), **cls,
               ref_primary=prim, ref_other={k: v for k, v in ref.items() if k != "count"}, readings={})
    for name, dd in R["det"].items():
        hits, fa, un = match(dd["alarms"], rx, prim["complete"])
        first = dd["alarms"][0] if dd["alarms"] else None
        other = {}
        for k in ("chi_peak", "weff1"):
            if ref.get(k) is not None and first is not None:
                other[k] = dict(first_onset_err=first["onset_x"] - lx(ref[k]), first_latency=first["alarm_x"] - lx(ref[k]))
        spac = [None] + [rx[i] - rx[i - 1] for i in range(1, len(rx))]
        for h, s in zip(hits, spac):
            h["spacing_prev"] = s
        out["readings"][name] = dict(alarms=dd["alarms"], y_end_rel=dd["y_end_rel"], hits=hits, false_alarms=len(fa), false_alarm_x=[a["onset_x"] for a in fa],
                                     false_before_first=sum(1 for a in fa if rx and a["onset_x"] < rx[0] - TOL), unreferenced=len(un), vs_other=other)
    return out


def cmd_score(a):
    extra = [heldout_root(k) / "runs" for k in ("tm", "pl")]
    rows = corpus_rows(extra_roots=extra if a.heldout else ())
    out = dict(generated=utcnow(), driver_sha256=sha256(__file__), params=dict(Z=Z, HOLD=HOLD, MIN_SEG=MIN_SEG, DELTA=DELTA, WINDOW=WINDOW, N_INIT=N_INIT, TOL=TOL), rows=[])
    for c, d in rows:
        try:
            out["rows"].append(score_row(c, d))
        except Exception as e:  # a row whose columns differ is recorded, never silently dropped
            out["rows"].append(dict(corpus=c, id=d.name, error=repr(e)))
        print(c, d.name, flush=True)
    jdump(out, ROOT / ("scores_heldout.json" if a.heldout else "scores.json"))


def group_of(r):
    if r["kind"] == "circuit" and not r["diagonal"]:
        return "circuit_offdiag"
    if r["kind"] == "circuit":
        return "circuit_diag"
    if r["kind"] == "matched_rbm":
        return "rbm_diag" if r["diagonal"] else "rbm_offdiag"
    if r["kind"] == "one_temp_rbm":
        return "rbm1t_diag" if r["diagonal"] else "rbm1t_offdiag"
    return r["kind"] + ("_diag" if r["diagonal"] else "")


def summarize(rows, reading, select=lambda r: True):
    R = [r for r in rows if "error" not in r and reading in r["readings"] and select(r)]
    hits = [h for r in R for h in r["readings"][reading]["hits"]]
    first = [r["readings"][reading]["hits"][0] for r in R if r["readings"][reading]["hits"]]
    fh = [h for h in first if h["hit"]]
    later = [h for r in R for h in r["readings"][reading]["hits"][1:]]
    def med(v):
        return float(np.median(v)) if v else None
    return dict(n_rows=len(R), n_refs=len(hits), hits=sum(h["hit"] for h in hits), misses=sum(not h["hit"] for h in hits),
                hit_rate=(sum(h["hit"] for h in hits) / len(hits)) if hits else None,
                first_hit_rate=(len(fh) / len(first)) if first else None, first_abs_err_med=med([abs(h["onset_err"]) for h in fh]), first_err_med=med([h["onset_err"] for h in fh]),
                first_latency_med=med([h["latency"] for h in fh]), first_latency_q90=float(np.quantile([h["latency"] for h in fh], 0.9)) if fh else None,
                later_refs=len(later), later_hits=sum(h["hit"] for h in later),
                later_hit_wide=[sum(h["hit"] for h in later if h["spacing_prev"] >= 0.4), sum(1 for h in later if h["spacing_prev"] >= 0.4)],
                later_hit_mid=[sum(h["hit"] for h in later if 0.3 <= h["spacing_prev"] < 0.4), sum(1 for h in later if 0.3 <= h["spacing_prev"] < 0.4)],
                later_hit_close=[sum(h["hit"] for h in later if h["spacing_prev"] < 0.3), sum(1 for h in later if h["spacing_prev"] < 0.3)],
                false_alarms=sum(r["readings"][reading]["false_alarms"] for r in R), fa_per_row=(sum(r["readings"][reading]["false_alarms"] for r in R) / len(R)) if R else None,
                false_before_first=sum(r["readings"][reading]["false_before_first"] for r in R), unreferenced=sum(r["readings"][reading]["unreferenced"] for r in R),
                rows_no_alarm=sum(1 for r in R if not r["readings"][reading]["alarms"]))


def cmd_tables(a):
    S = jload(ROOT / "scores.json"); rows = S["rows"]
    if (ROOT / "scores_heldout.json").exists():
        H = [r for r in jload(ROOT / "scores_heldout.json")["rows"] if r.get("corpus") == "heldout"]
    else:
        H = []
    groups = sorted({group_of(r) for r in rows if "error" not in r})
    out = dict(generated=utcnow(), errors=[r for r in rows if "error" in r], groups={}, by_corpus={}, heldout={})
    for g in groups:
        out["groups"][g] = {rd: summarize(rows, rd, lambda r, g=g: group_of(r) == g) for rd in READINGS}
    for c in CORPORA:
        out["by_corpus"][c] = {g: {rd: summarize(rows, rd, lambda r, g=g, c=c: r["corpus"] == c and group_of(r) == g) for rd in READINGS} for g in groups
                               if any(r["corpus"] == c and group_of(r) == g for r in rows if "error" not in r)}
    for g in sorted({group_of(r) for r in H}):
        out["heldout"][g] = {rd: summarize(H, rd, lambda r, g=g: group_of(r) == g) for rd in READINGS}
    jdump(out, ROOT / "tables.json")
    L = ["# Detector scores", "", f"generated {out['generated']} from scores.json (driver {S['driver_sha256'][:12]})", ""]
    def block(title, D):
        L.append(f"## {title}"); L.append("")
        L.append("| group | reading | rows | refs | hits | first hit | first abs err med (dec) | first latency med / q90 (dec) | later hits wide / mid / close | false alarms (per row) | before first | rows w/o alarm |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for g, rr in D.items():
            for rd, s in rr.items():
                if not s["n_rows"]:
                    continue
                f = lambda v: "-" if v is None else f"{v:.3f}"
                L.append(f"| {g} | {rd} | {s['n_rows']} | {s['n_refs']} | {s['hits']} | {f(s['first_hit_rate'])} | {f(s['first_abs_err_med'])} | {f(s['first_latency_med'])} / {f(s['first_latency_q90'])} | "
                         f"{s['later_hit_wide'][0]}/{s['later_hit_wide'][1]}, {s['later_hit_mid'][0]}/{s['later_hit_mid'][1]}, {s['later_hit_close'][0]}/{s['later_hit_close'][1]} | {s['false_alarms']} ({f(s['fa_per_row'])}) | {s['false_before_first']} | {s['rows_no_alarm']} |")
        L.append("")
    block("All corpora by group", out["groups"])
    for c, D in out["by_corpus"].items():
        block(f"{c}", D)
    if out["heldout"]:
        block("Held-out rows", out["heldout"])
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def cmd_coord(a):
    st = dict(agent="clln_edges_dissipation_onset", task="clln-e4-dissipation-onset", updated=utcnow(), cpu_cores=a.cores, gpu=False, note=a.note)
    jdump(st, COORD)


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("synth"); s.add_argument("--reps", type=int, default=20)
    s = sub.add_parser("heldout"); s.add_argument("--kind", required=True); s.add_argument("--shape", required=True); s.add_argument("--arm", required=True); s.add_argument("--seed", type=int, required=True)
    s = sub.add_parser("score"); s.add_argument("--heldout", action="store_true")
    sub.add_parser("tables")
    s = sub.add_parser("posthoc"); s.add_argument("--scores", default="scores.json"); s.add_argument("--out", default="posthoc.json")
    s = sub.add_parser("posthoc_dirs"); s.add_argument("--scores", default="scores.json"); s.add_argument("--out", default="posthoc_dirs.json")
    s = sub.add_parser("noise"); s.add_argument("--levels", nargs="+", type=float, default=[0.0, 0.003, 0.01, 0.03]); s.add_argument("--draws", type=int, default=2)
    sub.add_parser("figures")
    s = sub.add_parser("coord"); s.add_argument("--cores", default=""); s.add_argument("--note", default="")
    a = ap.parse_args(argv)
    dict(synth=cmd_synth, heldout=cmd_heldout, score=cmd_score, tables=cmd_tables, coord=cmd_coord, posthoc=cmd_posthoc, posthoc_dirs=cmd_posthoc_dirs, noise=cmd_noise, figures=cmd_figures)[a.cmd](a)



# ---------------------------------------------------------------------------------------------------------------------
# post hoc readings (written after scores.json; labelled post hoc in every output)
# ---------------------------------------------------------------------------------------------------------------------
def posthoc_rows(rows, reading, ref_kind):
    """Re-match a row's alarms against another reference: 'weff1' (the mean-field crossing, first onset only), or 'count_or_weff1' (the count
    onsets where present, else weff1)."""
    lx = lambda s: float(np.log10(s + 10.0)); out = []
    for r in rows:
        if "error" in r or reading not in r["readings"]:
            continue
        al = r["readings"][reading]["alarms"]
        if ref_kind == "count_or_weff1" and r["ref_primary"]["kind"] == "count":
            rx = [lx(s) for s in r["ref_primary"]["steps"]]; complete = True
        else:
            w = r["ref_other"].get("weff1"); rx = [lx(w)] if w is not None else []; complete = False
        h, f, u = match(al, rx, complete)
        out.append(dict(id=r["id"], corpus=r["corpus"], group=group_of(r), n_small=min(r["n_v"], r["n_h"]), n_v=r["n_v"], n_h=r["n_h"], hits=h, fa=len(f),
                        fa_before=sum(1 for a in f if rx and a["onset_x"] < rx[0] - TOL), unref=len(u), first_alarm=al[0]["onset_x"] if al else None, first_ref=rx[0] if rx else None))
    return out


def cmd_posthoc(a):
    rows = jload(ROOT / a.scores)["rows"]; out = dict(generated=utcnow(), label="POST HOC (after scores.json): not the declared scoring", source=a.scores, refs={}, offset_by_size={})
    for ref_kind in ("weff1", "count_or_weff1"):
        out["refs"][ref_kind] = {}
        for rd in READINGS:
            P = posthoc_rows(rows, rd, ref_kind)
            for g in sorted({p["group"] for p in P}):
                Q = [p for p in P if p["group"] == g]
                first = [p["hits"][0] for p in Q if p["hits"]]; fh = [h for h in first if h["hit"]]
                allh = [h for p in Q for h in p["hits"]]
                out["refs"][ref_kind].setdefault(g, {})[rd] = dict(n_rows=len(Q), first_hit_rate=len(fh) / len(first) if first else None, hits=sum(h["hit"] for h in allh), refs=len(allh),
                                                                   first_err_med=float(np.median([h["onset_err"] for h in fh])) if fh else None,
                                                                   first_latency_med=float(np.median([h["latency"] for h in fh])) if fh else None,
                                                                   fa_per_row=sum(p["fa"] for p in Q) / len(Q), fa_before_per_row=sum(p["fa_before"] for p in Q) / len(Q),
                                                                   unref_per_row=sum(p["unref"] for p in Q) / len(Q))
    # the first alarm's offset from the mean-field crossing against the smaller layer's size (circuit and matched RBM off the diagonal)
    for rd in READINGS:
        P = [p for p in posthoc_rows(rows, rd, "weff1") if p["group"] in ("circuit_offdiag", "rbm_offdiag", "rbm1t_offdiag") and p["first_alarm"] is not None and p["first_ref"] is not None]
        by = {}
        for p in P:
            by.setdefault((p["group"], p["n_small"]), []).append(p["first_alarm"] - p["first_ref"])
        out["offset_by_size"][rd] = [dict(group=g, n_small=n, rows=len(v), q10=float(np.quantile(v, 0.1)), median=float(np.median(v)), q90=float(np.quantile(v, 0.9))) for (g, n), v in sorted(by.items())]
    jdump(out, ROOT / a.out)
    for ref_kind, D in out["refs"].items():
        print("==", ref_kind)
        for g, dd in D.items():
            for rd, s in dd.items():
                print(f"{g:24s} {rd:5s} rows {s['n_rows']:3d} first-hit {s['first_hit_rate'] if s['first_hit_rate'] is None else round(s['first_hit_rate'], 3)} hits {s['hits']}/{s['refs']} "
                      f"err {s['first_err_med'] if s['first_err_med'] is None else round(s['first_err_med'], 3)} lat {s['first_latency_med'] if s['first_latency_med'] is None else round(s['first_latency_med'], 3)} "
                      f"fa/row {s['fa_per_row']:.2f} (before {s['fa_before_per_row']:.2f}) unref/row {s['unref_per_row']:.2f}")
    for rd, L in out["offset_by_size"].items():
        print("== offset first alarm - weff1 by smaller layer,", rd)
        for e in L:
            print(f"  {e['group']:15s} n_small {e['n_small']:5d} rows {e['rows']:3d} median {e['median']:+.3f} [{e['q10']:+.3f}, {e['q90']:+.3f}]")



def direction_refs():
    """The landed staircase analyses' per-direction onsets (Parts AZ, BC, BG direction_table): per pair the node-weighted gain crossing, else the rms
    count onset, else the chi doubling; only pairs with any onset. POST HOC references (read after the scoring)."""
    out = {}
    for c in ("e4_rkm_twomode", "e4_rkm_twomode_2", "e4_rkm_twomode_3"):
        for r in jload(REPO / "results" / c / "analysis.json")["rows"]:
            refs = []
            for t in r.get("direction_table") or []:
                for k in ("onset_gain_step", "onset_rms_step", "onset_chi2x_step"):
                    if t.get(k) is not None:
                        refs.append(dict(pair=t["pair"], step=int(t[k]), source=k)); break
            out[(c, r["id"])] = sorted(refs, key=lambda e: e["step"])
    return out


def cmd_posthoc_dirs(a):
    rows = jload(ROOT / a.scores)["rows"]; D = direction_refs(); lx = lambda s: float(np.log10(s + 10.0))
    out = dict(generated=utcnow(), label="POST HOC: staircase rows scored against every ordering direction of the landed direction tables", rows=[], summary={})
    for r in rows:
        if "error" in r or (r["corpus"], r["id"]) not in D:
            continue
        refs = D[(r["corpus"], r["id"])]; rx = [lx(e["step"]) for e in refs]; e = dict(corpus=r["corpus"], id=r["id"], n_v=r["n_v"], n_h=r["n_h"], refs=refs, readings={})
        for rd in READINGS:
            if rd not in r["readings"]:
                continue
            h, f, _ = match(r["readings"][rd]["alarms"], rx, True)
            for i, hh in enumerate(h):
                hh["spacing_prev"] = rx[i] - rx[i - 1] if i else None
            e["readings"][rd] = dict(hits=h, fa=len(f), fa_x=[a_["onset_x"] for a_ in f])
        out["rows"].append(e)
    for rd in READINGS:
        H = [h for e in out["rows"] for h in e["readings"].get(rd, {}).get("hits", [])]; fh = [h for h in H if h["hit"]]
        out["summary"][rd] = dict(rows=len(out["rows"]), refs=len(H), hits=len(fh), err_med=float(np.median([h["onset_err"] for h in fh])), abs_err_med=float(np.median([abs(h["onset_err"]) for h in fh])),
                                  latency_med=float(np.median([h["latency"] for h in fh])), latency_q90=float(np.quantile([h["latency"] for h in fh], 0.9)),
                                  fa=sum(e["readings"][rd]["fa"] for e in out["rows"]), fa_per_row=sum(e["readings"][rd]["fa"] for e in out["rows"]) / len(out["rows"]),
                                  by_spacing={b: [sum(h["hit"] for h in H if h["spacing_prev"] is not None and lo <= h["spacing_prev"] < hi), sum(1 for h in H if h["spacing_prev"] is not None and lo <= h["spacing_prev"] < hi)]
                                              for b, lo, hi in (("<0.3", -1, 0.3), ("0.3-0.4", 0.3, 0.4), (">=0.4", 0.4, 9))})
        print(rd, json.dumps(out["summary"][rd]))
    jdump(out, ROOT / a.out)



def cmd_noise(a):
    """POST HOC: the detector on each circuit off-diagonal row's readings with Gaussian relative noise per checkpoint added (a chip that reads fewer
    sweeps per checkpoint), scored against the count onsets where present, else the mean-field crossing weff1."""
    rows = [r for r in jload(ROOT / "scores.json")["rows"] if "error" not in r and group_of(r) == "circuit_offdiag"]
    lx = lambda s: float(np.log10(s + 10.0)); rng = np.random.default_rng(20261116); out = dict(generated=utcnow(), label="POST HOC noise robustness", levels=a.levels, draws=a.draws, cells={})
    acc = {}
    for r in rows:
        d = REPO / r["path"]; M = load_metrics(d); fin = np.isfinite(M["sig_sigma_lin_cv"]); x = np.log10(M["step"][fin] + 10.0)
        if r["ref_primary"]["kind"] == "count":
            rx = [lx(s) for s in r["ref_primary"]["steps"]]; complete = True
        else:
            w = r["ref_other"].get("weff1"); rx = [lx(w)] if w is not None else []; complete = False
        for rd, col in READINGS.items():
            if col not in M:
                continue
            y = M[col][fin]; y = -y if (rd == "dEh" and np.nanmean(y[:N_INIT]) < 0) else y; yr = rel_series(y)
            for lev in a.levels:
                for k in range(a.draws):
                    h, f, _ = match(detect(x, yr * (1 + lev * rng.standard_normal(yr.size))), rx, complete)
                    c = acc.setdefault((rd, lev), dict(refs=0, hits=0, first=0, first_hit=0, fa=0, rows=0, errs=[]))
                    c["refs"] += len(h); c["hits"] += sum(z["hit"] for z in h); c["fa"] += len(f); c["rows"] += 1
                    if h:
                        c["first"] += 1; c["first_hit"] += int(h[0]["hit"])
                        if h[0]["hit"]:
                            c["errs"].append(h[0]["onset_err"])
        print(r["id"], flush=True)
    for (rd, lev), c in acc.items():
        out["cells"][f"{rd}_{lev}"] = dict(reading=rd, noise=lev, row_draws=c["rows"], hit_rate=c["hits"] / max(c["refs"], 1), first_hit_rate=c["first_hit"] / max(c["first"], 1),
                                            fa_per_row=c["fa"] / max(c["rows"], 1), first_err_med=float(np.median(c["errs"])) if c["errs"] else None)
    jdump(out, ROOT / "noise.json")
    for k, v in out["cells"].items():
        print(k, json.dumps(v))



def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    F = ROOT / "figures"; F.mkdir(exist_ok=True)
    rows = {(r["corpus"], r["id"]): r for r in jload(ROOT / "scores.json")["rows"] if "error" not in r}
    D = direction_refs(); lx = lambda s: float(np.log10(s + 10.0))
    cols = dict(lin="#1f5fa8", dEh="#c7671b", flips="#3b8f3b")
    picks = [("e4_rkm_twomode", "fashion14_paper_b20_nh784_s0_bias"), ("e4_rkm_twomode", "fashion14_paper_b20_nh49_s0_bias"),
             ("e4_rkm_twomode_3", "fashion28_paper_b20_nh3136_s0_r01s3"), ("e4_rkm_dissip_size", "planted2000_paper_nh500_s0")]
    fig, axs = plt.subplots(len(picks), 1, figsize=(8, 3.0 * len(picks)), sharex=False)
    for ax, key in zip(axs, picks):
        r = rows[key]; R = row_detections(REPO / r["path"]); x = R["x"]
        M = R["M"]; fin = R["fin"]
        for rd, col in READINGS.items():
            y = M[col][fin]; y = -y if (rd == "dEh" and np.nanmean(y[:N_INIT]) < 0) else y
            ax.plot(x, rel_series(y), color=cols[rd], lw=1, label=rd)
            for al in r["readings"][rd]["alarms"]:
                ax.axvline(al["onset_x"], color=cols[rd], ls=":", lw=1)
        for s_ in r["ref_primary"]["steps"]:
            ax.axvline(lx(s_), color="k", lw=1.5, alpha=0.5)
        for e in D.get(key, []):
            ax.plot([lx(e["step"])], [ax.get_ylim()[1]], marker="v", color="k")
        if r["ref_other"].get("weff1"):
            ax.plot([lx(r["ref_other"]["weff1"])], [ax.get_ylim()[0]], marker="^", color="m")
        ax.set_title(f"{r['id']} (N_v {r['n_v']}, N_h {r['n_h']}); grey: count onsets, black v: direction onsets, magenta ^: weff1; dotted: alarms", fontsize=8)
        ax.set_ylabel("reading / init")
    axs[0].legend(fontsize=8); axs[-1].set_xlabel("log10(update + 10)")
    fig.tight_layout(); fig.savefig(F / "staircases.png", dpi=130); plt.close(fig)
    P = jload(ROOT / "posthoc.json")["offset_by_size"]
    fig, ax = plt.subplots(figsize=(6, 4))
    for rd in READINGS:
        L = [e for e in P[rd] if e["group"] == "circuit_offdiag"]
        n = np.array([e["n_small"] for e in L]); m = np.array([e["median"] for e in L]); lo = np.array([e["q10"] for e in L]); hi = np.array([e["q90"] for e in L])
        ax.errorbar(n * (1 + 0.04 * list(READINGS).index(rd)), m, yerr=[m - lo, hi - m], marker="o", color=cols[rd], label=rd, capsize=2)
    ax.axhline(0, color="k", lw=0.8); ax.set_xscale("log"); ax.set_xlabel("smaller layer size"); ax.set_ylabel("first onset estimate - weff1 crossing (decades)")
    ax.set_title("circuit off-diagonal rows: median and 10-90 range", fontsize=9); ax.legend(); fig.tight_layout(); fig.savefig(F / "offset_vs_size.png", dpi=130); plt.close(fig)
    if (ROOT / "noise.json").exists():
        N = jload(ROOT / "noise.json")["cells"]
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
        for rd in READINGS:
            C = sorted([c for c in N.values() if c["reading"] == rd], key=lambda c: c["noise"])
            nz = [max(c["noise"], 1e-3) for c in C]
            ax[0].plot(nz, [c["hit_rate"] for c in C], marker="o", color=cols[rd], label=rd); ax[1].plot(nz, [c["fa_per_row"] for c in C], marker="o", color=cols[rd])
        for k in ax:
            k.set_xscale("log"); k.set_xlabel("added relative noise per checkpoint (0 plotted at 1e-3)")
        ax[0].set_ylabel("hit rate (count or weff1)"); ax[1].set_ylabel("false alarms per row"); ax[0].legend(); fig.tight_layout(); fig.savefig(F / "noise.png", dpi=130); plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
