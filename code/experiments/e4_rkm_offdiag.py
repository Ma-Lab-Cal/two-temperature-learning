"""Task clln-e4-rkm-offdiag: the scaling variable of the binarized Kirchhoff machine's first transition (RESEARCH_PLAN.md effort 4 Q4; the
smallest extension of the Bachtis-grid scout's driver experiments/e4_rkm_bachtis.py, whose machinery this module installs under its own root).

The question. The Bachtis-grid scout (results/e4_rkm_bachtis) found the first transition's susceptibility peak growing about as N^(1/2) along
the N_h = N_v diagonal (14.1, 23.4, 34.9 at N 500, 1000, 2000 on the circuit) but following N_v^0.57 N_h^0.10 (circuit; the RBM N_v^0.60
N_h^0.21) over every resolved realization at N_v 20 to 2000 and N_h 10 to 2560: a grid with N_h proportional to N_v cannot distinguish the
visible-layer law from Bachtis's N = sqrt(N_v N_h). Two off-diagonal shapes decide it, (N_v, N_h) = (500, 2000) and (2000, 500): under the
visible-layer law the two peaks differ by about a factor 2 (about 16 against 30 on the circuit), under Bachtis's law both read about 23. One
N_v = N_h = 4000 realization per machine extends the diagonal a further factor 2 (the visible-layer law about 52, the N^(1/2) law about 49).

What is new over the Bachtis driver (everything else is the scout's, imported):
  shapes     SHAPES: (planted500, N_h 2000), (planted2000, N_h 500), (planted4000, N_h 4000); the planted4000 set is the same generator at
             N_v 4000 (fixed per-pixel strengths, c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0)
  schedule   keyed by SHAPE (`<dataset>_<arm>_nh<N_h>[_ft]`): the pilot (seed 0, dense cadence) sets the first-transition window and the
             ft rows' budget per shape and machine (`ft_schedule_from_pilot`)
  analysis   the Bachtis scout's first-transition estimator (`e4_rkm_bachtis.curves_of`, `peak_first`) on the new rows; the two-parameter
             size law chi_peak = C N_v^alpha N_h^beta re-fitted over the scout's realizations (its first_transition.json on the branch) plus
             these, with standard errors; the direct off-diagonal ratio chi_peak(2000, 500) / chi_peak(500, 2000) against the two
             predictions; the N 4000 point against the diagonal's slope; the hidden chi and the sampler's tau at the peak

Commands (results under results/e4_rkm_offdiag/):
  data | bench | pilot --shape S --arm A | schedule | declare | amend | run --shape S --arm A --seed k | analyze | figures | coord
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402

EXP = "e4_rkm_offdiag"
ROOT = results_dir(EXP)
BACHTIS_ROOT = results_dir("e4_rkm_bachtis")
COORD = Path("coord/clln_edges_rkm_offdiag_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

NEW_DATASETS = {"planted4000": dict(kind="planted", n_v=4000, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0)}
# shape name -> (dataset, N_h); the shapes' N = sqrt(N_v N_h) are 1000, 1000, 4000
SHAPES = {"a": ("planted500", 2000), "b": ("planted2000", 500), "d4000": ("planted4000", 4000)}
SIZES = {"planted500": [2000], "planted2000": [500], "planted4000": [4000]}
ARMS = C.ARMS
PILOT_STEPS = {("a", "paper"): 2000, ("a", "rbm_pcd"): 2000, ("b", "paper"): 2000, ("b", "rbm_pcd"): 2000, ("d4000", "paper"): 1200, ("d4000", "rbm_pcd"): 800}
# the pilot's chi schedule per shape and arm, (until, every) pairs read as Run.chi_due reads them (SVD every 10 throughout): the off-diagonal
# circuit pilots every 10 (the ladder's rise carried 37 to 86 points at every 10), their RBM pilots every 5 to 600 (the RBM's rise at N 2000
# carried 10 points at every 10); at N 4000 the dense window sits over the rise the diagonal's trend predicts (the circuit's mean departing
# at about 370 updates and the first covariance mode at about 500; the RBM's mean at about 100), every 10 elsewhere
PILOT_SCHEDULE = {("a", "paper"): [(2000, 10)], ("a", "rbm_pcd"): [(600, 5), (2000, 10)], ("b", "paper"): [(2000, 10)], ("b", "rbm_pcd"): [(600, 5), (2000, 10)],
                  ("d4000", "paper"): [(200, 10), (700, 5), (1200, 10)], ("d4000", "rbm_pcd"): [(500, 5), (800, 10)]}


def n_chi_checkpoints(schedule):
    """How many chi checkpoints a schedule of (until, every) pairs takes from step 1 to the last `until`."""
    n = 0; prev = 0
    for until, every in schedule:
        n += sum(1 for t in range(prev + 1, until + 1) if t % every == 0); prev = until
    return n

_ORIG = {}


def install():
    """Install the Bachtis driver's machinery, then move its root and the collapse driver's root, coordination file and dataset table to
    this task's (never at import: the test modules share one process)."""
    if _ORIG:
        return
    B.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, DATASETS=dict(C.DATASETS))
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; C.DATASETS.update(NEW_DATASETS)


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()
    B.restore()


def shape_of(name):
    ds, nh = SHAPES[name]; return ds, nh


def schedule_path():
    return ROOT / "pilots" / "schedule.json"


def run_setting(dataset, nh, arm, tag=""):
    """The Bachtis setting with this SHAPE's and arm's chi schedule and budget from schedule.json (key `<dataset>_<arm>_nh<nh>[_<tag>]`)
    and the RBM init sigma0 = 0.632 / (sqrt(N_v) + sqrt(N_h)) (the Bachtis rule, as the brief declares it; the circuit's own init bulk
    w_eff is sqrt(beta) (sqrt(N_v) + sqrt(N_h)) / sqrt(N) = 0.671 on the off-diagonal shapes and 0.632 on the diagonal)."""
    S = dict(B.SETTING); S["sizes"] = SIZES
    sp = schedule_path()
    if sp.exists():
        allsch = jload(sp); key = f"{dataset}_{arm}_nh{nh}" + (f"_{tag}" if tag else "")
        sch = allsch.get(key)
        if sch:
            S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]
            if sch.get("budget"):
                S["steps"] = S["steps_mnist"] = int(sch["budget"])
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, nh, dataset, S)
    return S


def make_run(shape, arm, seed, steps=None, tag="", every=None, setting=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, arm, tag=tag)
    return B.Run(ds, arm, nh, seed, "cpu", S, B.get_rates(), steps=steps, tag=tag, every=every)


def ft_schedule_from_pilot(pf, dep, pilot_steps, budget_margin=1.25, min_budget=500):
    """The first-transition row's cadence and budget from a pilot: the budget is the first-transition window's end (the first collapse of
    chi after its peak, `peak_first`'s window) times `budget_margin`, at least 2x the step at the peak, rounded up to 10, capped at the
    pilot's length; chi every 5 from half the mean's departure to the window's end and every 10 elsewhere; when the pilot's rise carried
    fewer than 8 points at its cadence the rise cadence is 2. pf is `peak_first` (with step_at_peak, window_end_step, n_points_in_rise,
    cadence_in_rise), dep the departure steps [mean, 1, 2, 3, 4]."""
    peak = int(pf["step_at_peak"]); end = int(pf.get("window_end_step") or peak)
    budget = int(min(pilot_steps, max(min_budget, 2 * peak, budget_margin * end)))
    budget = int(math.ceil(budget / 10.0) * 10)
    t_mean = dep[0] if dep and dep[0] else peak // 2
    lo = int(max(0, (t_mean // 2) // 10 * 10))
    rise_every = 5 if pf.get("n_points_in_rise", 0) * (10.0 / max(pf.get("cadence_in_rise", 10), 1)) >= 8 else 2
    hi = int(min(budget, math.ceil(max(end, peak + 50) / 10.0) * 10))
    sched = [(lo, 10), (hi, rise_every), (budget, 10)] if lo > 0 else [(hi, rise_every), (budget, 10)]
    return dict(chi_schedule=sched, budget=budget, step_at_peak=peak, window_end_step=end, mean_departure=dep[0] if dep else None)


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    """The planted4000 set's spectrum (and the two reused sets', regenerated under this root by the same generator and seed) in the Bachtis
    data report's format."""
    rep = {}
    for name in ("planted500", "planted2000", "planted4000"):
        D = C.get_data(name); S = D["spins"]; n_v = S.shape[1]
        mean_dir = D["mean"] / np.linalg.norm(D["mean"]); ce = D["cov_eig"]
        row = dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(S.mean(0)).mean()),
                   cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)), cov_eig_bulk_k=float(ce[K_MODES]),
                   gap_over_bulk=[float((ce[i] - ce[i + 1]) / ce[K_MODES]) for i in range(K_MODES)], eig_over_nv=[float(ce[i] / n_v) for i in range(K_MODES)],
                   chi_data_nv=[float(mean_dir @ np.cov(S.T) @ mean_dir)] + [float(ce[b]) for b in range(K_MODES)], c=D["c"].tolist())
        al = np.abs(D["cov_modes"][:, :K_MODES + 1].T @ D["xi"].T / math.sqrt(n_v)); row["align_cov_modes_vs_planted"] = al.tolist()
        rep[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k != "align_cov_modes_vs_planted"}), flush=True)
    bach = jload(BACHTIS_ROOT / "data" / "data_report.json") if (BACHTIS_ROOT / "data" / "data_report.json").exists() else {}
    rep["_check"] = {n: dict(bachtis_top3=bach[n]["cov_eig_top8"][:3], here_top3=rep[n]["cov_eig_top8"][:3]) for n in ("planted500", "planted2000") if n in bach}
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    """Per shape and arm: the solo cost of one update, one SVD checkpoint, one chi checkpoint (one thread), and the cost of the declared
    pilot and of a first-transition row of the Bachtis ladder's length (bench.json)."""
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape in a.shapes:
        ds, nh = shape_of(shape)
        for arm in a.arms:
            S = dict(run_setting(ds, nh, arm)); S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
            t = time.time(); r = B.Run(ds, arm, nh, 0, "cpu", S, B.get_rates(), steps=100, tag="bench", every=10 ** 9); t_init = time.time() - t
            r.t0 = time.time(); t = time.time()
            for _ in range(a.n_upd):
                r.update()
            t_upd = (time.time() - t) / a.n_upd
            W = r.model.W.detach().cpu().numpy(); t = time.time(); U, Sv, Vt = rkm.svd_np(W); t_svd = time.time() - t
            t = time.time(); r.checkpoint(0); t_ckpt = time.time() - t
            kk = min(K_MODES + 2, len(Sv)); t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
            t = time.time(); r.operating_points(); t_ops = time.time() - t
            t_svd_ckpt = t_ckpt - t_chi - t_ops
            ps = PILOT_STEPS[(shape, arm)]; n_ckpt = n_chi_checkpoints(PILOT_SCHEDULE[(shape, arm)])
            row = dict(n_v=r.n_v, nh=nh, N=r.N, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_checkpoint_s=t_ckpt, t_svd_checkpoint_s=t_svd_ckpt, t_chi_s=t_chi, t_ops_s=t_ops,
                       pilot_steps=ps, pilot_chi_checkpoints=n_ckpt, est_pilot_h=(ps * t_upd + n_ckpt * (t_svd_ckpt + t_chi + t_ops)) / 3600,
                       est_ft_row_h_1440_dense=(1440 * t_upd + 204 * (t_svd_ckpt + t_chi + t_ops)) / 3600, load_at_bench=float(open("/proc/loadavg").read().split()[0]))
            out[f"{ds}_{arm}_nh{nh}"] = row
            print(shape, ds, arm, nh, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            jdump(out, ROOT / "bench.json")


def pilot_record(r, steps):
    """The pilot's departures, the first-transition peak (the Bachtis estimator) and the window's end step."""
    dep = base.pilot_departures(r)
    M = {k: np.array([m.get(k, np.nan) for m in r.metrics]) for k in r.metrics[-1]}
    cfg = dict(n_v=r.n_v, nh=r.nh)
    depd = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in depd.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    if pf:
        y = cur["u1"]["chi_first"]; fin = np.where(np.isfinite(y))[0]
        pf["window_end_step"] = int(cur["u1"]["step"][fin[-1]]) if fin.size else None
        pf["window_start_step"] = int(cur["u1"]["step"][fin[0]]) if fin.size else None
        st = cur["u1"]["step"]; i = int(np.nanargmax(y)); pf["cadence_in_rise"] = int(st[i] - st[i - 1]) if i > 0 else 10
    return dict(departures=dep, peak_first=pf, weff_u1_end=float(M["weff_u1"][-1]), sv1_end=float(M["sv1"][-1]),
                align_end=[float(M[f"mode{b}_align"][-1]) for b in range(5)], seconds=float(M["t"][-1]), n_chi_points=int(np.isfinite(M["chi_u1"]).sum()))


def cmd_pilot(a):
    """Part 1 / Part 3: one arm of one shape, seed 0, the shape's pilot length, SVD every 10, chi every 10 with the declared dense window
    (PILOT_SCHEDULE); records the departures, the first-transition peak and window, and the ft schedule it implies."""
    ds, nh = shape_of(a.shape)
    steps = a.steps or PILOT_STEPS[(a.shape, a.arm)]
    sched = [tuple(int(x) for x in part.split(":")) for part in a.schedule.split(",")] if a.schedule else PILOT_SCHEDULE[(a.shape, a.arm)]
    S = dict(run_setting(ds, nh, a.arm)); S["chi_schedule"] = [(min(u, steps), e) for u, e in sched]; S["chi_every"] = 10
    r = B.Run(ds, a.arm, nh, a.seed, "cpu", S, B.get_rates(), steps=steps, tag="pilot" + a.tag, every=10)
    r.train()
    rec = dict(shape=a.shape, dataset=ds, arm=a.arm, nh=nh, n_v=r.n_v, N=r.N, steps=steps, rate=r.rate, chi_schedule=S["chi_schedule"], **pilot_record(r, steps))
    if rec["peak_first"]:
        rec["implied_ft"] = ft_schedule_from_pilot(rec["peak_first"], rec["departures"], steps)
    p = ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}{('_' + a.tag) if a.tag else ''}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    """The ft schedules from the finished pilots (pilots/schedule.json, keys `<dataset>_<arm>_nh<nh>_ft`); idempotent, a pilot without a
    first-transition peak writes no key (its ft rows wait)."""
    out = jload(schedule_path()) if schedule_path().exists() else {}
    for p in sorted((ROOT / "pilots").glob("planted*_nh*.json")):
        r = jload(p)
        if not r.get("peak_first") or "_" in p.stem.split("_nh")[1]:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ft"
        sch = ft_schedule_from_pilot(r["peak_first"], r["departures"], r["steps"]); sch["pilot"] = p.name; sch["note"] = "first-transition row: the pilot's window with the dense cadence through the rise"
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, schedule_path())


def cmd_declare(a):
    rates = B.get_rates()
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-offdiag",
        base="the Bachtis-grid scout's declaration results/e4_rkm_bachtis/declared.json (branch clln-e4-rkm-bachtis, 1b33deb7) with its five amendments for every clause not restated here: the machines, the rate, the observables, the first-transition estimator (amendment 4), the ft rows (amendment 5)",
        question="the scaling variable of the first transition: the visible layer's size N_v (the scout's two-parameter law N_v^0.57 N_h^0.10 on the circuit, N_v^0.60 N_h^0.21 on the RBM) or Bachtis's N = sqrt(N_v N_h) (alpha = beta = 1/4 at b = 1/2)",
        shapes={k: dict(dataset=v[0], n_v=C.DATASETS[v[0]]["n_v"], nh=v[1], N=math.sqrt(C.DATASETS[v[0]]["n_v"] * v[1])) for k, v in SHAPES.items()},
        data=dict(planted500="the Bachtis scout's set (the same generator, modes, noise and seed; regenerated under this root, spectrum checked against its data report)",
                  planted2000="the same", planted4000="the same generator at N_v 4000 (fixed per-pixel strengths, c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0): lambda_1 expected about 590 (295.4 at N_v 2000 doubled)"),
        models="the Bachtis scout's binarized Kirchhoff machine and +-1 RBM control exactly (beta 0.1, PCD-1, minibatch 64, the circuit's init N(0, 1e-3 S), v0 1 V, leak 1e-4 S; the RBM's init sigma0 = 0.632 / (sqrt(N_v) + sqrt(N_h)): 0.00943 on both off-diagonal shapes, 0.00500 at 4000; note that the circuit's own init bulk w_eff is sqrt(beta) (sqrt(N_v) + sqrt(N_h)) / sqrt(N) = 0.671 on the off-diagonal shapes against the RBM's 0.632, a 6 percent difference the brief's rule accepts)",
        rates=dict(rule="the Bachtis scout's: 0.1 x the collapse scout's sized rates on every dataset", paper=rates["planted500"]["paper"], rbm_pcd=rates["planted500"]["rbm_pcd"]),
        part1=dict(rows="one pilot per shape and machine at seed 0 (tag pilot): the off-diagonal shapes 2000 updates (SVD every 10; chi every 10 on the circuit, every 5 to 600 then 10 on the RBM), counted as realizations",
                   sets="the first-transition window and the ft budget per shape and machine (ft_schedule_from_pilot: the budget 1.25x the window's end, at least 2x the step at the peak, capped at the pilot's length; chi every 5 from half the mean's departure to the window's end, every 10 elsewhere, every 2 in the rise when the pilot's rise carried fewer than 8 points per 10 updates)"),
        part2=dict(rows="the off-diagonal first-transition rows (tag ft): seeds 1 to 3 for each of the two shapes and both machines, 12 rows, run to the end of the first transition's window only, seed-major order (seed 1: a paper, a rbm, b paper, b rbm; then seed 2; then seed 3)"),
        part3=dict(rows="N_v = N_h = 4000, one dense realization per machine: the pilot (the circuit 1200 updates, chi every 10 to 200, every 5 to 700, every 10 to 1200: 170 chi checkpoints; the RBM 800 updates, chi every 5 to 500 then 10: 130 checkpoints), run solo (two lanes' worth) after Part 2; seed 1 of each only if Parts 1 to 3 complete within 14 h of the declaration (the RBM's first, 3.0 h, then the circuit's, 6.1 h), inside the one-day budget; the expected first transition from the diagonal's trend: the mean's departure about 370 updates on the circuit (970 / 700 / 510 at N 500 / 1000 / 2000) and about 100 on the RBM (560 / 290 / 150)"),
        part4=dict(reading=["the first-transition peak (geometric mean over realizations with the spread), its width in w_eff, w_eff at the peak, the hidden chi^h and the sampler's tau at the peak, per shape and machine, in the Bachtis table's form with its ladder rows beside",
                            "the two-parameter law chi_peak = C N_v^alpha N_h^beta re-fitted over the Bachtis scout's realizations (its first_transition.json: ft rows, pilots, and the collapse scout's rows with at least 3 points in the rise) plus these, with standard errors; also over the N_v >= 500 realizations alone",
                            "the direct ratio chi_peak(2000, 500) / chi_peak(500, 2000) with its standard error (the log-sd of the realizations propagated) against the two predictions",
                            "the N 4000 point against the ladder's diagonal slope (500, 1000, 2000) extrapolated, and the slope with it",
                            "the hidden chi beside the visible one; tau at the peak"],
                   figures=["figures/size_dependence.png: the Bachtis size-dependence panel (first-transition peak against N) with the new points marked, and the same against N_v", "figures/offdiag_rise.png: the two off-diagonal chi rises against w_eff per machine, every realization"]),
        estimator="the Bachtis scout's first_window / peak_first (amendment 4): the window from the point where u1 aligns with the mode that departs first (the mean) to the first collapse of chi after its first prominent peak; the peak, the w_eff at it, the half-rise, the hidden chi^h, tau and the connected chi inside that window",
        predictions=dict(
            visible_layer_law=dict(ratio_b_over_a=2.0, ratio_from_fit=float(4 ** (0.57 - 0.10)), circuit_peak_a_500_2000=16.0, circuit_peak_b_2000_500=30.0, circuit_peak_4000=52.0,
                                   note="from the scout's N_v^0.57 N_h^0.10: the ratio 4^0.47 = 1.9; the peaks 16 and 30 from the ladder's 23.4 at N 1000 scaled by (1/2)^0.57 2^0.10 = 0.72 and 2^0.57 (1/2)^0.10 = 1.39 (16.9 and 32.4); the N 4000 peak from the ladder's diagonal slope 0.57 applied to 34.9 (51.8)"),
            bachtis_law=dict(ratio_b_over_a=1.0, circuit_peak_a_500_2000=23.0, circuit_peak_b_2000_500=23.0, circuit_peak_4000=49.0,
                             note="N = sqrt(N_v N_h) with b = 1/2: both off-diagonal shapes have N 1000 and read the ladder's 23.4; the N 4000 peak 34.9 x sqrt(2) = 49.4"),
            rbm="the RBM control shows the circuit's exponents either way (the scout's identity): under the visible-layer law its ratio is 4^(0.60 - 0.21) = 1.7, under Bachtis's 1",
            decision="the ratio chi_peak(2000, 500) / chi_peak(500, 2000) on the circuit, read against its standard error: inside 1.5 to 2.6 is the visible-layer law, inside 0.8 to 1.25 is Bachtis's law, elsewhere neither and the two-parameter fit over every realization decides; the two predictions are log(2) = 0.69 apart against a realization spread of 5 to 10 percent (the geometric mean of 4 realizations carries a log standard error of about 0.04 per shape, the ratio about 0.06)",
            n4000="the measured N 4000 peak against 52 (the diagonal slope 0.57 continued) and 49 (N^(1/2)): one realization per machine cannot separate them (the realization spread 5 to 10 percent against a 6 percent difference); the row tests the continued growth (both predict about 50; a peak under 40 or over 65 breaks both)"),
        compute=dict(lanes="CPU only, single-thread torch (OMP and torch threads 1); ONE lane on logical core 15 at first, a second on core 14 only after a full hour of half-hour reads with the replica's median under 9.3 s per sample, never a third; the N 4000 rows count as two lanes and run only with no other lane live",
                     pace_rule="read the ngspice release replica's half-hour pace every 30 min (pace.sh 0.5, read-only), exclude a seed whose latest logged step is older than 20 min, judge the median of the current seeds; hold the lane added last (SIGSTOP by pid) on two consecutive reads with the median over 9.8, release on two consecutive reads under 9.3; every read and action in pace_log.txt",
                     budget="about one day at the lane budget (bench.json, solo on core 15 at a machine load of 15 to 16): Part 1 the 4 off-diagonal pilots 1.0 lane-hour (the circuit 0.32 to 0.38 h, the RBM 0.14), Part 2 the 12 ft rows about 2.6 lane-hours (a circuit ft row about 0.35 h, an RBM row 0.11), Part 3 the two N 4000 pilots solo 9.1 h (the circuit 6.1 h: 170 chi checkpoints at 103 + 15 s and 1200 updates at 1.46 s; the RBM 3.0 h: 130 checkpoints at 27 + 54 s); about 12 to 13 h of wall time at one to two lanes, the N 4000 rows last",
                     cut_order=["Part 3 seed 1 (conditional, see part3)", "the N 4000 RBM pilot", "the N 4000 circuit pilot", "seed 3 of Part 2 (b then a, RBM then circuit)"],
                     order="lane 1 (core 15): the four off-diagonal pilots in the order a paper, a rbm, b paper, b rbm, then the ft rows seed-major with mkdir claims; lane 2 (core 14) joins the ft rows when the pace rule allows; the N 4000 circuit pilot then the RBM pilot solo on core 15 after every off-diagonal row has landed; the analysis after each part"),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


def cmd_run(a):
    ds, nh = shape_of(a.shape)
    key = f"{ds}_{a.arm}_nh{nh}" + (f"_{a.tag}" if a.tag else "")
    if a.tag and not (schedule_path().exists() and key in jload(schedule_path())):
        print("no schedule for", key); sys.exit(3)
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """Part 2's rows in seed-major order (lines `run SHAPE ARM SEED ft`)."""
    rows = []
    for s in (1, 2, 3):
        for shape in ("a", "b"):
            for arm in ARMS:
                rows.append(f"run {shape} {arm} {s} ft")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def my_realizations():
    """This task's finished rows (ft and pilot) with the Bachtis first-transition estimator applied."""
    out = []
    for p in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        M, cfg = C.load_run(d); dep = base.departures(M, cfg)
        cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
        pf = B.peak_first(cur["u1"])
        y = cur["u1"].get("chi_first"); fin = np.where(np.isfinite(y))[0] if y is not None else np.array([])
        src = "pilot" if "_pilot" in d.name else "ft"
        out.append(dict(id=d.name, dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], source=src, steps=int(M["step"][-1]),
                        departures={b: v["step"] for b, v in dep.items()}, order=[b for _, b in sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])],
                        peak_first=pf, window=[int(cur["u1"]["step"][fin[0]]), int(cur["u1"]["step"][fin[-1]])] if fin.size else None,
                        n_chi_points=int(np.isfinite(M["chi_u1"]).sum()), seconds=float(M["t"][-1]), _curve=cur["u1"]))
    return out


def bachtis_points(ft_json):
    """(n_v, n_h, chi_peak, arm, dataset, source) over the Bachtis scout's resolved realizations, exactly the point set of its two-parameter
    fit (ft rows and pilots on every set; the collapse scout's rows with at least 3 chi points in the rise on planted20 / 80, mnist7 / 14)."""
    pts = []
    for e in ft_json["table"].values():
        for r in e["ft"] + e["pilots"]:
            pts.append(dict(n_v=e["n_v"], nh=e["nh"], chi_peak=r["chi_peak"], arm=e["arm"], dataset=e["dataset"], source="bachtis_ft" if r in e["ft"] else "bachtis_pilot", seed=r["seed"],
                            w_at_peak=r.get("w_at_peak"), w_width=r.get("w_width"), chih_peak=r.get("chih_peak"), tau_peak=r.get("tau_peak"), chiabs_peak=r.get("chiabs_peak")))
        if e["dataset"] in ("planted20", "planted80", "mnist7", "mnist14"):
            for r in e["rows"]:
                if r["n_points_in_rise"] >= 3:
                    pts.append(dict(n_v=e["n_v"], nh=e["nh"], chi_peak=r["chi_peak"], arm=e["arm"], dataset=e["dataset"], source="scout_row", seed=r["seed"],
                                    w_at_peak=r.get("w_at_peak"), w_width=r.get("w_width"), chih_peak=r.get("chih_peak"), tau_peak=r.get("tau_peak"), chiabs_peak=r.get("chiabs_peak")))
    return pts


def fit_two_parameter(pts):
    """log chi = alpha log N_v + beta log N_h + c by least squares, with standard errors from the residual variance."""
    if len(pts) < 4:
        return None
    A = np.array([[math.log(p["n_v"]), math.log(p["nh"]), 1.0] for p in pts]); y = np.array([math.log(p["chi_peak"]) for p in pts])
    if np.linalg.matrix_rank(A) < 3:
        return dict(degenerate=True, n=len(pts), note="N_v and N_h are collinear over this point set (a diagonal cannot separate alpha from beta)")
    coef = np.linalg.lstsq(A, y, rcond=None)[0]; resid = y - A @ coef; dof = max(len(pts) - 3, 1); s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    return dict(alpha_nv=float(coef[0]), beta_nh=float(coef[1]), log_c=float(coef[2]), se_alpha=float(math.sqrt(cov[0, 0])), se_beta=float(math.sqrt(cov[1, 1])), se_logc=float(math.sqrt(cov[2, 2])),
                n=len(pts), rms_log_resid=float(math.sqrt(s2)), alpha_minus_beta=float(coef[0] - coef[1]), se_alpha_minus_beta=float(math.sqrt(max(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1], 0))))


def gstats(vals):
    v = np.array([x for x in vals if x is not None and np.isfinite(x) and x > 0])
    if v.size == 0:
        return None
    lg = np.log(v)
    return dict(n=int(v.size), gmean=float(np.exp(lg.mean())), min=float(v.min()), max=float(v.max()), log_sd=float(lg.std(ddof=1)) if v.size > 1 else None,
                log_se=float(lg.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else None, values=v.tolist())


def slope_fit(points):
    pts = [(math.log(N), math.log(y)) for N, y in points if y and N]
    if len(pts) < 2:
        return None
    x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); A = np.vstack([x, np.ones_like(x)]).T
    b, c = np.linalg.lstsq(A, y, rcond=None)[0]
    return dict(slope=float(b), intercept=float(c), n=len(pts))


def under_resolved(pf):
    """Amendment 3's flag, factored out of `cmd_analyze` at the landing unchanged: a first-transition realization whose half-rise point is its
    peak point (no chi sample between the base and the top, as the N 4000 RBM pilot's single sample at the 5-update cadence) is left out of
    the means and the fits."""
    return bool(pf) and pf["w_half"] is not None and pf["w_half"] >= pf["w_at_peak"]


def offdiag_ratio(stats_a, stats_b, alpha=0.57, beta=0.10):
    """The direct off-diagonal ratio chi_peak(2000, 500) / chi_peak(500, 2000) from the two shapes' realization statistics (`gstats` of the
    resolved realizations: the geometric mean and the standard error of the log), factored out of `cmd_analyze` at the landing unchanged:
    the ratio and its 16 to 84 band, the two predictions (the visible-layer law 4^(alpha - beta) from the Bachtis scout's fit, Bachtis's 1)
    in standard errors, the implied alpha - beta and the declared decision clause (1.5 to 2.6 the visible-layer law, 0.8 to 1.25 Bachtis's,
    elsewhere neither)."""
    la, lb = math.log(stats_a["gmean"]), math.log(stats_b["gmean"])
    se = math.sqrt((stats_a["log_se"] or 0) ** 2 + (stats_b["log_se"] or 0) ** 2)
    ratio = math.exp(lb - la)
    verdict = "visible_layer_law" if 1.5 <= ratio <= 2.6 else ("bachtis_law" if 0.8 <= ratio <= 1.25 else "neither")
    return dict(peak_a_500_2000=stats_a["gmean"], peak_b_2000_500=stats_b["gmean"], ratio_b_over_a=ratio, log_ratio=lb - la, log_se=se,
                ratio_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)], n_a=stats_a["n"], n_b=stats_b["n"],
                predicted_visible_layer=float(4 ** (alpha - beta)), predicted_bachtis=1.0, verdict=verdict,
                sigmas_from_bachtis=float((lb - la) / se) if se else None, sigmas_from_visible=float((lb - la - math.log(4 ** (alpha - beta))) / se) if se else None,
                implied_alpha_minus_beta=float((lb - la) / math.log(4)), implied_alpha_minus_beta_se=float(se / math.log(4)))


def cmd_analyze(a):
    mine = my_realizations()
    bach = jload(BACHTIS_ROOT / "first_transition.json")
    bpts = bachtis_points(bach)
    # the per-shape table: this task's realizations
    table = {}
    for r in mine:
        pf = r["peak_first"]
        if not pf:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}"
        e = table.setdefault(key, dict(dataset=r["dataset"], arm=r["arm"], nh=r["nh"], n_v=r["n_v"], N=r["N"], realizations=[]))
        e["realizations"].append(dict(id=r["id"], seed=r["seed"], source=r["source"], chi_peak=pf["chi_peak"], under_resolved=under_resolved(pf), w_at_peak=pf["w_at_peak"], w_half=pf["w_half"],
                                      w_width=(pf["w_at_peak"] - pf["w_half"]) if pf["w_half"] is not None else None, n_points_in_rise=pf["n_points_in_rise"], step_at_peak=pf["step_at_peak"],
                                      chih_peak=pf.get("chih_peak"), tau_peak=pf["tau_peak"], tauh_peak=pf.get("tauh_peak"), chiabs_peak=pf["chiabs_peak"], window=r["window"], departures=r["departures"], seconds=r["seconds"]))
    for e in table.values():
        rs = [r for r in e["realizations"] if not r["under_resolved"]]
        e["n_under_resolved"] = len(e["realizations"]) - len(rs)
        e["chi_peak"] = gstats([r["chi_peak"] for r in rs])
        for q in ("w_at_peak", "w_half", "w_width", "chih_peak", "tau_peak", "tauh_peak", "chiabs_peak", "n_points_in_rise", "step_at_peak"):
            vals = [r[q] for r in rs if r.get(q) is not None]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["chih_over_chi"] = float(np.mean([r["chih_peak"] / r["chi_peak"] for r in rs if r.get("chih_peak")])) if any(r.get("chih_peak") for r in rs) else None
    # the Bachtis ladder rows beside (gmean of the resolved realizations)
    ladder = {k: dict(dataset=e["dataset"], arm=e["arm"], nh=e["nh"], n_v=e["n_v"], N=e["N"], gmean_resolved=e["gmean_resolved"], n_resolved=e["n_resolved"],
                      w_width=e.get("w_width_resolved_mean"), tau_peak=e.get("tau_peak_resolved_mean"), chih_peak=e.get("chih_peak_resolved_mean"), w_at_peak=e.get("w_at_peak_resolved_mean"),
                      values=[r["chi_peak"] for r in e["ft"] + e["pilots"]])
              for k, e in bach["table"].items() if e["gmean_resolved"] and e["N"] >= 300}
    # the off-diagonal ratio and the predictions
    def resolved(r):
        return bool(r["peak_first"]) and not under_resolved(r["peak_first"])
    mypts = [dict(n_v=r["n_v"], nh=r["nh"], chi_peak=r["peak_first"]["chi_peak"], arm=r["arm"], dataset=r["dataset"], source="offdiag_" + r["source"], seed=r["seed"]) for r in mine if resolved(r)]
    res = dict(table=table, ladder=ladder, fits={}, ratio={}, n4000={}, bachtis_slopes=bach["slopes"])
    for arm in ARMS:
        ea = table.get(f"planted500_{arm}_nh2000"); eb = table.get(f"planted2000_{arm}_nh500")
        if ea and eb and ea["chi_peak"] and eb["chi_peak"]:
            fit_b = bach["slopes"].get(f"nv_nh_fit_{arm}", {})
            res["ratio"][arm] = offdiag_ratio(ea["chi_peak"], eb["chi_peak"], fit_b.get("alpha_nv", 0.57), fit_b.get("beta_nh", 0.10))
        # the two-parameter law: the Bachtis points alone (reproduces its fit), plus these rows, and the N_v >= 500 realizations alone
        bp = [p for p in bpts if p["arm"] == arm]; mp = [p for p in mypts if p["arm"] == arm]
        res["fits"][arm] = dict(bachtis_only=fit_two_parameter(bp), bachtis_plus_offdiag=fit_two_parameter(bp + [p for p in mp if p["nh"] != 4000 or p["n_v"] != 4000]),
                                bachtis_plus_all=fit_two_parameter(bp + mp), nv_ge_500_all=fit_two_parameter([p for p in bp + mp if p["n_v"] >= 500]),
                                nv_ge_500_bachtis=fit_two_parameter([p for p in bp if p["n_v"] >= 500]), n_offdiag_points=len(mp))
        # the HIDDEN layer's peak under the same law (chih_peak in place of chi_peak): the brief's "hidden chi beside the visible one"
        hp = [dict(p, chi_peak=p["chih_peak"]) for p in bp if p.get("chih_peak")]
        hm = [dict(n_v=r["n_v"], nh=r["nh"], chi_peak=r["peak_first"]["chih_peak"], arm=r["arm"]) for r in mine if r["arm"] == arm and resolved(r) and r["peak_first"].get("chih_peak")]
        res["fits"][arm]["hidden_bachtis_plus_all"] = fit_two_parameter(hp + hm); res["fits"][arm]["hidden_bachtis_only"] = fit_two_parameter(hp)
        # the N 4000 point against the ladder's diagonal (500, 1000, 2000)
        lad = [(e["N"], e["gmean_resolved"]) for e in ladder.values() if e["arm"] == arm and e["dataset"] in ("planted500", "planted1000", "planted2000") and e["nh"] == e["n_v"]]
        sf = slope_fit(lad); e4 = table.get(f"planted4000_{arm}_nh4000")
        if sf:
            pred = math.exp(sf["intercept"] + sf["slope"] * math.log(4000)); pred_half = math.exp(sf["intercept"] + sf["slope"] * math.log(2000)) * math.sqrt(2)
            row = dict(ladder_slope=sf["slope"], predicted_4000_from_ladder_slope=pred, predicted_4000_sqrt=pred_half, ladder_points=lad)
            if e4 and e4["chi_peak"]:
                row.update(measured_4000=e4["chi_peak"]["gmean"], n=e4["chi_peak"]["n"], slope_with_4000=slope_fit(lad + [(4000.0, e4["chi_peak"]["gmean"])])["slope"],
                           slope_2000_to_4000=float(math.log(e4["chi_peak"]["gmean"] / dict(lad)[2000.0]) / math.log(2)) if 2000.0 in dict(lad) else None,
                           ratio_measured_over_ladder_pred=e4["chi_peak"]["gmean"] / pred, ratio_measured_over_sqrt_pred=e4["chi_peak"]["gmean"] / pred_half)
            res["n4000"][arm] = row
    res["realizations"] = [{k: v for k, v in r.items() if k != "_curve"} for r in mine]
    res["note"] = "first-transition chi peak along u1 (N_v normalization, paramagnet 1); the Bachtis estimator (first_window / peak_first); the Bachtis points from results/e4_rkm_bachtis/first_transition.json on the branch"
    jdump(res, ROOT / "first_transition.json")
    # tables.md
    L = ["# The first transition on the off-diagonal shapes and at N 4000 (first_transition.json); the Bachtis ladder rows beside", "",
         "| machine | N_v | N_h | N | realizations (chi peak along u1) | geometric mean | log sd | w_eff at the peak | width of the rise (w_eff) | hidden chi^h | chi^h / chi | tau at the peak | connected chiabs | points in the rise | step at the peak | source |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def f(x, fmt="{:.3g}"):
        return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"
    for arm in ARMS:
        for k, e in sorted(ladder.items(), key=lambda kv: kv[1]["N"]):
            if e["arm"] != arm or e["dataset"] not in ("planted500", "planted1000", "planted2000"):
                continue
            L.append(f"| {arm} | {e['n_v']} | {e['nh']} | {e['N']:.0f} | {', '.join(f'{v:.1f}' for v in e['values'])} | {e['gmean_resolved']:.1f} | - | {f(e['w_at_peak'], '{:.3f}')} | {f(e['w_width'], '{:.3f}')} | {f(e['chih_peak'])} | - | {f(e['tau_peak'])} | - | - | - | Bachtis ladder |")
        for k, e in sorted(table.items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
            if e["arm"] != arm or not e["chi_peak"]:
                continue
            c = e["chi_peak"]
            ur = [r for r in e["realizations"] if r["under_resolved"]]
            ur_s = (" (under-resolved, excluded: " + ", ".join("{:.1f}".format(r["chi_peak"]) for r in ur) + ")") if ur else ""
            L.append(f"| {arm} | {e['n_v']} | {e['nh']} | {e['N']:.0f} | {', '.join(f'{v:.1f}' for v in c['values'])}{ur_s} | {c['gmean']:.1f} | {f(c['log_sd'], '{:.3f}')} | {f(e['w_at_peak_mean'], '{:.3f}')} | {f(e['w_width_mean'], '{:.3f}')} | {f(e['chih_peak_mean'])} | {f(e['chih_over_chi'], '{:.3f}')} | {f(e['tau_peak_mean'])} | {f(e['chiabs_peak_mean'])} | {f(e['n_points_in_rise_mean'], '{:.0f}')} | {f(e['step_at_peak_mean'], '{:.0f}')} | this task ({', '.join(sorted({r['source'] for r in e['realizations']}))}) |")
    L += ["", "# The off-diagonal ratio chi_peak(2000, 500) / chi_peak(500, 2000) (first_transition.json ratio)", "",
          "| machine | peak (500, 2000) | peak (2000, 500) | ratio | 16 to 84 | predicted visible-layer | predicted Bachtis | sigmas from Bachtis | sigmas from visible | implied alpha - beta | verdict |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, r in res["ratio"].items():
        L.append(f"| {arm} | {r['peak_a_500_2000']:.1f} (n {r['n_a']}) | {r['peak_b_2000_500']:.1f} (n {r['n_b']}) | {r['ratio_b_over_a']:.2f} | {r['ratio_16_84'][0]:.2f} to {r['ratio_16_84'][1]:.2f} | {r['predicted_visible_layer']:.2f} | 1.00 | {f(r['sigmas_from_bachtis'], '{:.1f}')} | {f(r['sigmas_from_visible'], '{:.1f}')} | {r['implied_alpha_minus_beta']:.2f} +- {r['implied_alpha_minus_beta_se']:.2f} | {r['verdict']} |")
    L += ["", "# The two-parameter law chi_peak = C N_v^alpha N_h^beta (first_transition.json fits)", "", "| machine | point set | n | alpha (N_v) | beta (N_h) | alpha - beta | rms log residual |", "|---|---|---|---|---|---|---|"]
    for arm, fs in res["fits"].items():
        for name, ft in fs.items():
            if isinstance(ft, dict) and not ft.get("degenerate"):
                L.append(f"| {arm} | {name}{' (chi^h)' if name.startswith('hidden') else ''} | {ft['n']} | {ft['alpha_nv']:.3f} +- {ft['se_alpha']:.3f} | {ft['beta_nh']:.3f} +- {ft['se_beta']:.3f} | {ft['alpha_minus_beta']:.3f} +- {ft['se_alpha_minus_beta']:.3f} | {ft['rms_log_resid']:.3f} |")
    L += ["", "# N 4000 against the ladder's diagonal (first_transition.json n4000)", "", "| machine | ladder slope (500 to 2000) | predicted 4000 (slope) | predicted 4000 (N^1/2) | measured | slope with 4000 | slope 2000 to 4000 |", "|---|---|---|---|---|---|---|"]
    for arm, r in res["n4000"].items():
        L.append(f"| {arm} | {r['ladder_slope']:.3f} | {r['predicted_4000_from_ladder_slope']:.1f} | {r['predicted_4000_sqrt']:.1f} | {f(r.get('measured_4000'), '{:.1f}')} | {f(r.get('slope_with_4000'), '{:.3f}')} | {f(r.get('slope_2000_to_4000'), '{:.3f}')} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "first_transition.json"); bach = jload(BACHTIS_ROOT / "first_transition.json")
    mine = my_realizations()
    # 1. the size dependence: the Bachtis points (ft rows, pilots, the scout's resolved rows) against N and against N_v, the new points marked
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    cols = {"paper": "C0", "rbm_pcd": "C2"}
    for arm in ARMS:
        col = cols[arm]
        for e in bach["table"].values():
            if e["arm"] != arm:
                continue
            mk = "o" if e["dataset"].startswith("planted") else "^"
            for r in e["ft"] + e["pilots"]:
                ax[0].plot(e["N"], r["chi_peak"], mk, color=col, ms=4, alpha=0.5); ax[1].plot(e["n_v"], r["chi_peak"], mk, color=col, ms=4, alpha=0.5)
            if e["dataset"] in ("planted20", "planted80", "mnist7", "mnist14"):
                for r in e["rows"]:
                    if r["n_points_in_rise"] >= 3:
                        ax[0].plot(e["N"], r["chi_peak"], mk, color=col, ms=3, alpha=0.3, mfc="none"); ax[1].plot(e["n_v"], r["chi_peak"], mk, color=col, ms=3, alpha=0.3, mfc="none")
        lad = sorted([(e["N"], e["gmean_resolved"]) for e in bach["table"].values() if e["arm"] == arm and e["gmean_resolved"] and e["dataset"] in ("planted500", "planted1000", "planted2000")])
        if lad:
            ax[0].plot([p[0] for p in lad], [p[1] for p in lad], "-", color=col, lw=1.5, label=f"{arm}: Bachtis ladder N_h = N_v (gmean)")
            ax[1].plot([p[0] for p in lad], [p[1] for p in lad], "-", color=col, lw=1.5, label=f"{arm}: Bachtis ladder N_h = N_v (gmean)")
        for k, e in res["table"].items():
            if e["arm"] != arm or not e["chi_peak"]:
                continue
            mk = "s" if e["n_v"] != e["nh"] else "D"
            lab = f"{arm}: ({e['n_v']}, {e['nh']}) gmean {e['chi_peak']['gmean']:.1f} (n {e['chi_peak']['n']})"
            for r in e["realizations"]:
                fc = "none" if r.get("under_resolved") else col     # hollow: an under-resolved realization (amendment 3), outside the means
                ax[0].plot(e["N"], r["chi_peak"], mk, color=col, ms=7, mec="k", alpha=0.8, mfc=fc); ax[1].plot(e["n_v"], r["chi_peak"], mk, color=col, ms=7, mec="k", alpha=0.8, mfc=fc)
            ax[0].plot(e["N"], e["chi_peak"]["gmean"], mk, color="k", ms=10, mfc="none", mew=1.5, label=lab)
            ax[1].plot(e["n_v"], e["chi_peak"]["gmean"], mk, color="k", ms=10, mfc="none", mew=1.5)
        ft = res["fits"].get(arm, {}).get("bachtis_plus_all")
        if ft:
            nv = np.array([20, 4000.0])
            for nh_ref, ls in ((500, ":"), (2000, "--")):
                ax[1].plot(nv, np.exp(ft["log_c"]) * nv ** ft["alpha_nv"] * nh_ref ** ft["beta_nh"], ls, color=col, lw=0.8, label=f"{arm}: fit N_v^{ft['alpha_nv']:.2f} N_h^{ft['beta_nh']:.2f} at N_h {nh_ref}")
    Ns = np.array([20, 4000.0]); ax[0].plot(Ns, 1.6 * (Ns / 20) ** 0.5, ":", color="gray", label="N^(1/2) (mean field)")
    for x, xl in zip(ax, ("N = sqrt(N_v N_h)", "N_v")):
        x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel(xl); x.set_ylabel("FIRST transition: N_v chi peak along u1"); x.legend(fontsize=6)
    ax[0].set_title("squares: off-diagonal shapes (500, 2000) and (2000, 500); diamonds: (4000, 4000), hollow = under-resolved (excluded); small: the Bachtis scout's realizations", fontsize=8)
    ax[1].set_title("the same against the visible layer's size", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "size_dependence.png", dpi=120); plt.close(fig)
    # 2. the off-diagonal chi rises against w_eff, every realization, per machine; the N 4000 rise beside
    fig, ax = plt.subplots(2, 3, figsize=(16, 8))
    for i, arm in enumerate(ARMS):
        for j, (ds, nh, title) in enumerate((("planted500", 2000, "(N_v 500, N_h 2000)"), ("planted2000", 500, "(N_v 2000, N_h 500)"), ("planted4000", 4000, "(N_v 4000, N_h 4000)"))):
            for r in mine:
                if r["arm"] != arm or r["dataset"] != ds or r["nh"] != nh:
                    continue
                c = r["_curve"]; fin = np.isfinite(c["chi_first"])
                ax[i, j].plot(c["w"], c["chi"], "-", color="gray", lw=0.5, alpha=0.5)
                ax[i, j].plot(c["w"][fin], c["chi"][fin], "o-", ms=2.5, lw=0.9, label=f"seed {r['seed']} ({r['source']}): peak {r['peak_first']['chi_peak']:.1f}" if r["peak_first"] else f"seed {r['seed']}")
                if "chih" in c:
                    ax[i, j].plot(c["w"][fin], c["chih"][fin], "x", ms=3, alpha=0.5)
            ax[i, j].axvline(1.0, color="k", ls=":", lw=0.8); ax[i, j].set_yscale("log"); ax[i, j].set_xlabel("w_eff of u1"); ax[i, j].set_ylabel("N_v chi along u1 (x: N_h chi^h along v1)")
            ax[i, j].set_title(f"{arm} {title}: the first transition's window (gray: the whole row)", fontsize=9); ax[i, j].legend(fontsize=6)
            ax[i, j].set_xlim(0.5, 1.6)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "offdiag_rise.png", dpi=120); plt.close(fig)
    print("figures written")


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_offdiag_agent",
             task="clln-edges E4 (task clln-e4-rkm-offdiag): the scaling variable of the binarized Kirchhoff machine's first transition (off-diagonal shapes and N 4000); CPU only, single-thread torch, lanes on logical cores 15, 4 and 6 at most (coordinator 2026-10-25T23:49Z), no GPU process",
             proc_pattern="e4_rkm_offdiag.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="logical cores 15, 4 and 6 only; the ngspice release replica on 9-11 / 25-27 is the first claim and the effort 2 readings pool outranks this scout: the lane added last is SIGSTOPped on two half-hour reads with the replica's median over 9.8 s per sample"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the decisive rows of effort 4's Bachtis question; rows costed in results/e4_rkm_offdiag/bench.json")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data"); sub.add_parser("declare"); sub.add_parser("schedule"); sub.add_parser("figures"); sub.add_parser("queue"); sub.add_parser("analyze")
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+", default=list(SHAPES)); s.add_argument("--arms", nargs="+", default=list(ARMS)); s.add_argument("--n-upd", type=int, default=10)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS)); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default="", help="chi schedule as until:every,... (amendment 3's dense re-run)"); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS))
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default="ft"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
