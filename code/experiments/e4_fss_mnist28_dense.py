"""Task clln-e4-fss-mnist28-dense: the paper's real-data swap panel made final (RESEARCH_PLAN.md 13.1, the RKM thread; the swap scout's
follow-ups 1 and 2, `results/e4_fss_mnist28/` and docs/E4_PHASE.md Part AM). Everything but the row list, the matched-RBM arm and the
reading is the swap scout's driver (experiments/e4_fss_mnist28.py, on the off-diagonal, Bachtis and collapse drivers) installed under this
task's root; the matched RBM is the disorder scout's arm (experiments/e4_rkm_disorder.py `rbm_t`: rkm.ProbitRBM, the circuit's probit
conditionals with the conductance normalization frozen at its init mean, the circuit's init, rate and clip) through its Run class.

Part 1, the dense cadence: the circuit at (784, 3136) with chi at EVERY update through the first transition's rise (the swap scout's
dense protocol, schedule key `mnist28_paper_nh3136_ftd`: chi every 10 to 200, every update to 330, every 10 to 400) on the seeds whose
rows were read at cadence 5 (seeds 2 and 3) or at cadence 10 and under-resolved (the seed 0 pilot); seed 1's dense twin is the swap
scout's. The (784, 196) circuit rows' rises span 150 to 170 updates from the mean's departure to the peak (the landed metrics), so no
(784, 196) row qualifies for the dense cadence under the brief's 100-update clause (declared). The swap ratios are re-read with every
(784, 3136) circuit row dense.

Part 2, the temperature-matched RBM on real data: `rbm_t` at (784, 196) and (784, 3136), a pilot at seed 0 (chi every 5 through a wide
window), the dense schedule from the pilot, dense rows at seeds 1, 2 and 0; read with the same estimator (Part Q's first-transition window,
the full and connected peaks of both layers, the swap ratios, the layer split, the slaving identity) beside the circuit and the plain RBM.

Commands (results under results/e4_fss_mnist28_dense/):
  setup | declare | amend | pilot --shape S --arm rbm_t | schedule | run --shape S --arm A --seed k --tag ftd | queue | analyze | figures | coord
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402
from clln_edges import rkm  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as D  # noqa: E402
from experiments import e4_rkm_offdiag as O  # noqa: E402
from experiments import e4_fss_mnist28 as M  # noqa: E402

EXP = "e4_fss_mnist28_dense"
ROOT = results_dir(EXP)
SRC = results_dir("e4_fss_mnist28")              # the swap scout's landed rows (merged into this branch)
DISORDER_ROOT = results_dir("e4_rkm_disorder")
COORD = Path("coord/clln_edges_fss_mnist28_dense_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

DATASET, N_V, SHAPES = M.DATASET, M.N_V, M.SHAPES
ARMS3 = ("paper", "rbm_pcd", "rbm_t")
ARM_NAME = {"paper": "circuit (binarized Kirchhoff machine)", "rbm_pcd": "plain RBM (matched init)", "rbm_t": "temperature-matched RBM (rbm_t)"}
# the matched RBM's pilots: seed 0, chi every 5 over a window wide enough for either machine's timing (the circuit's mean departs at 190 and
# peaks at 275 at N_h 3136, 370 / 525 at N_h 196; the plain RBM's 80 / 130 and 190 / 300), SVD every 10
RBMT_PILOT_STEPS = {"m28_h3136": 800, "m28_h196": 1200}
RBMT_PILOT_SCHEDULE = {"m28_h3136": [(500, 5), (800, 10)], "m28_h196": [(900, 5), (1200, 10)]}
_ORIG = {}


def install():
    """The swap scout's machinery (which installs the off-diagonal, Bachtis and collapse drivers') with every root moved to this task's,
    the matched-RBM arm added to the arm table and the matched RBM's effective coupling patched in (never at import)."""
    if _ORIG:
        return
    M.install()
    _ORIG.update(M_ROOT=M.ROOT, O_ROOT=O.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT, D_ROOT=D.ROOT, C_COORD=C.COORD, O_COORD=O.COORD, M_COORD=M.COORD,
                 effective_coupling=C.effective_coupling, ARMS=dict(C.ARMS))
    M.ROOT = O.ROOT = B.ROOT = C.ROOT = D.ROOT = ROOT
    C.COORD = O.COORD = M.COORD = COORD
    C.ARMS["rbm_t"] = dict(D.NEW_ARMS["rbm_t"]); C.effective_coupling = effective_coupling


def restore():
    if not _ORIG:
        return
    M.ROOT = _ORIG["M_ROOT"]; O.ROOT = _ORIG["O_ROOT"]; B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; D.ROOT = _ORIG["D_ROOT"]
    C.COORD = _ORIG["C_COORD"]; O.COORD = _ORIG["O_COORD"]; M.COORD = _ORIG["M_COORD"]; C.effective_coupling = _ORIG["effective_coupling"]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    M.restore()


def effective_coupling(model, U, k, is_rbm, beta_paper):
    """The disorder scout's w_eff for the matched RBM (J = sqrt(2 beta N_v / pi) W / c_h, J' = sqrt(2 beta N_h / pi) W / c_v: the circuit's
    formula with M frozen at c), the collapse scout's for every other model."""
    if isinstance(model, rkm.ProbitRBM):
        W = model.W.detach().double()
        J = math.sqrt(2 * beta_paper * model.n_v / math.pi) * W / model.c_h
        Jp = math.sqrt(2 * beta_paper * model.n_h / math.pi) * W / model.c_v
        G = (Jp @ J.T).cpu().numpy()
        return [math.sqrt(max(float(U[:, al] @ G @ U[:, al]), 0.0)) for al in range(k)]
    return _ORIG["effective_coupling"](model, U, k, is_rbm, beta_paper)


def make_run(shape, arm, seed, steps=None, tag="", every=None, setting=None):
    """A circuit or plain-RBM row through the Bachtis Run (the swap scout's path), a matched-RBM row through the disorder scout's Run."""
    ds, nh = O.shape_of(shape)
    S = setting or O.run_setting(ds, nh, arm, tag=tag)
    if arm == "rbm_t":
        return D.Run(ds, arm, nh, seed, "cpu", S, D.get_rates(), steps=steps, tag=tag, every=every)
    return B.Run(ds, arm, nh, seed, "cpu", S, B.get_rates(), steps=steps, tag=tag, every=every)


def dense_schedule_from_pilot(pf, dep, pilot_steps):
    """The dense first-transition schedule from a pilot (the swap scout's ftd protocol, amendment 3: chi at every update from the mean's
    departure to 50 updates past the window's end, every 10 elsewhere; the budget 1.4x the window's end, at least the dense window's end
    plus 70, rounded up to 10, capped at the pilot's length)."""
    peak = int(pf["step_at_peak"]); end = int(pf.get("window_end_step") or peak)
    t_mean = dep[0] if dep and dep[0] else peak // 2
    lo = int(max(0, (t_mean // 10) * 10)); hi = int(math.ceil((end + 50) / 10.0) * 10)
    budget = int(min(pilot_steps, max(1.4 * end, hi + 70))); budget = int(math.ceil(budget / 10.0) * 10)
    hi = min(hi, budget)
    sched = [(lo, 10), (hi, 1), (budget, 10)] if lo > 0 else [(hi, 1), (budget, 10)]
    return dict(chi_schedule=sched, budget=budget, step_at_peak=peak, window_end_step=end, mean_departure=dep[0] if dep else None,
                note="dense first-transition row: chi at every update from the mean's departure to 50 past the window's end (the swap scout's ftd protocol)")


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def cmd_setup(a):
    """The rates (the swap scout's file plus the matched RBM at the circuit's rate, the disorder scout's rule), the schedule file (the swap
    scout's, with its dense `mnist28_paper_nh3136_ftd` key) and the data (rebuilt under this root by the collapse scout's loader and checked
    against the Bachtis scout's report) under this task's root."""
    (ROOT / "pilots").mkdir(parents=True, exist_ok=True); (ROOT / "data").mkdir(parents=True, exist_ok=True)
    r = jload(SRC / "rates.json")
    for name, d in r.items():
        if isinstance(d, dict):
            d["rbm_t"] = d["paper"]
    r["_rule"] = "the swap scout's rates (0.1 x the collapse scout's sized rates) with rbm_t at the circuit's rate (its W is in the circuit's units; the disorder scout's rule)"
    jdump(r, ROOT / "rates.json")
    sch = jload(SRC / "pilots" / "schedule.json")
    if not O.schedule_path().exists():
        jdump(sch, O.schedule_path())
    else:
        cur = jload(O.schedule_path()); cur.update({k: v for k, v in sch.items() if k not in cur}); jdump(cur, O.schedule_path())
    M.cmd_data(a)
    print("setup done", ROOT)


def cmd_pilot(a):
    """A matched-RBM pilot: seed 0, the wide cadence-5 window, SVD every 10; records the departures, the first-transition peak and window
    and the dense schedule it implies (pilots/<dataset>_rbm_t_nh<nh>.json)."""
    ds, nh = O.shape_of(a.shape)
    steps = a.steps or RBMT_PILOT_STEPS[a.shape]
    sched = [tuple(int(x) for x in part.split(":")) for part in a.schedule.split(",")] if a.schedule else RBMT_PILOT_SCHEDULE[a.shape]
    S = dict(O.run_setting(ds, nh, a.arm)); S["chi_schedule"] = [(min(u, steps), e) for u, e in sched]; S["chi_every"] = 10
    r = make_run(a.shape, a.arm, a.seed, steps=steps, tag="pilot" + a.tag, every=10, setting=S)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()
    rec = dict(shape=a.shape, dataset=ds, arm=a.arm, nh=nh, n_v=r.n_v, N=r.N, seed=a.seed, steps=steps, rate=r.rate, chi_schedule=S["chi_schedule"], **O.pilot_record(r, steps))
    if rec["peak_first"]:
        rec["implied_ftd"] = dense_schedule_from_pilot(rec["peak_first"], rec["departures"], steps)
    p = ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}{('_' + a.tag) if a.tag else ''}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    """The dense schedules of the matched RBM from its pilots (schedule.json keys `mnist28_rbm_t_nh<nh>_ftd`); idempotent, never
    overwrites a key already present."""
    sp = O.schedule_path(); out = jload(sp) if sp.exists() else {}
    for p in sorted((ROOT / "pilots").glob(f"{DATASET}_rbm_t_nh*.json")):
        r = jload(p)
        if not r.get("peak_first") or "_" in p.stem.split("_nh")[1]:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ftd"
        if key in out:
            print("kept", key, json.dumps(out[key])); continue
        sch = dense_schedule_from_pilot(r["peak_first"], r["departures"], r["steps"]); sch["pilot"] = p.name
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, sp)


def cmd_run(a):
    """A row; a matched-RBM dense row whose schedule key is missing waits for its shape's pilot record (another lane may be running the
    pilot: coordinator added lanes on cores 7 and 8 at 06:27Z, amendment 1) and writes the schedule itself, up to 3 h."""
    ds, nh = O.shape_of(a.shape)
    key = f"{ds}_{a.arm}_nh{nh}" + (f"_{a.tag}" if a.tag else "")

    def have():
        return O.schedule_path().exists() and key in jload(O.schedule_path())
    if a.tag and not have() and a.arm == "rbm_t" and a.tag == "ftd":
        t0 = time.time()
        while not have() and time.time() - t0 < 3 * 3600:
            if (ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}.json").exists():
                cmd_schedule(a)
            else:
                time.sleep(60)
    if a.tag and not have():
        print("no schedule for", key); sys.exit(3)
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """The lane's lines in the declared order: Part 1's dense circuit rows (seed 2, then seed 0), Part 2's pilots and schedule, its dense rows
    at seeds 1 and 2 on both shapes, then its third seed (0) on both shapes, then the circuit's seed 3 dense (the row beyond the brief)."""
    rows = ["run --shape m28_h3136 --arm paper --seed 2 --tag ftd", "run --shape m28_h3136 --arm paper --seed 0 --tag ftd",
            "pilot --shape m28_h3136 --arm rbm_t", "pilot --shape m28_h196 --arm rbm_t", "schedule"]
    for s in (1, 2):
        for shape in ("m28_h3136", "m28_h196"):
            rows.append(f"run --shape {shape} --arm rbm_t --seed {s} --tag ftd")
    for shape in ("m28_h3136", "m28_h196"):
        rows.append(f"run --shape {shape} --arm rbm_t --seed 0 --tag ftd")
    rows.append("run --shape m28_h3136 --arm paper --seed 3 --tag ftd")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def landed_circuit_rises():
    """The rise span of every landed circuit row (the swap scout's analysis.json): the mean's departure to the visible peak in updates, the
    points in the rise, the cadence; the brief's 100-update clause decides which (784, 196) rows take the dense cadence."""
    an = jload(SRC / "analysis.json"); out = {}
    for key, e in an["table"].items():
        if e["arm"] != "paper":
            continue
        for r in e["realizations"]:
            dep = r["departures"].get("0"); span = (r["step_v"] - dep) if dep else None
            out[r["id"]] = dict(nh=e["nh"], seed=r["seed"], source=r["source"], mean_departure=dep, step_at_peak=r["step_v"], rise_span_updates=span,
                                n_points_in_rise=r["n_points_in_rise"], window=r["window"], under_resolved=r["under_resolved"],
                                qualifies_for_dense=(span is not None and span < 100))
    return out


def cmd_declare(a):
    an = jload(SRC / "analysis.json"); rr = an["ratios"]; tab = an["table"]; chk = an["cadence_checks"]
    rises = landed_circuit_rises()
    circ = {q: rr["paper"]["ratios"][q]["ratio"] for q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h")}
    rbm = {q: rr["rbm_pcd"]["ratios"][q]["ratio"] for q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h")}
    c196, c3136 = tab["mnist28_paper_nh196"], tab["mnist28_paper_nh3136"]
    c_abs = {k: dict(visible=e["chiabs_v_over_sqrt_layer"], hidden=e["chiabs_h_over_sqrt_layer"]) for k, e in (("(784, 196)", c196), ("(784, 3136)", c3136))}
    c_abs_mean = float(np.exp(np.mean([math.log(v) for e in c_abs.values() for v in e.values()])))
    # Part T's residual: the matched RBM's first-transition peaks over the circuit's on the planted shapes (results/e4_rkm_disorder/analysis.json)
    partT = jload(DISORDER_ROOT / "analysis.json")["part_a"]["table"]
    resid = {k: (e["rbm_t"]["chi_peak"]["gmean"] / e["paper"]["chi_peak"]["gmean"]) for k, e in partT.items() if e.get("rbm_t", {}).get("chi_peak") and e.get("paper", {}).get("chi_peak")}
    d = dict(
        declared_at=utcnow(), task="clln-e4-fss-mnist28-dense",
        base="the swap scout's declaration results/e4_fss_mnist28/declared.json (its machines, rate, init, estimator, bands and amendments) for every clause not restated here; the disorder scout's declaration results/e4_rkm_disorder/declared.json for the matched RBM (rkm.ProbitRBM: the circuit's probit conditionals with the conductance normalization frozen at its init mean, the circuit's init N(0, 1e-3), rate 1.275e-6 and clip, float32; its rule the published contrastive form on binarized states)",
        question="(1) do the swap ratios of the circuit at (784, 3136) over (784, 196) stand when every (784, 3136) circuit row is read at the dense cadence (chi at every update through the rise), the cadence-5 rows having read about 6 percent low on the full peaks; (2) does the temperature-matched RBM reproduce the circuit's per-layer split (connected ratios 1.00 and 4.32, the constant 0.28 sqrt(N_layer)) on real data, as Part T's statement predicts from planted data",
        landed=dict(circuit_ratios=circ, rbm_ratios=rbm, circuit_connected_constants=c_abs, circuit_connected_constant_mean=c_abs_mean,
                    circuit_3136_peaks=dict(chi_v=c3136["chi_v"]["gmean"], chi_h=c3136["chi_h"]["gmean"], chiabs_v=c3136["chiabs_v"]["gmean"], chiabs_h=c3136["chiabs_h"]["gmean"], n=c3136["n_resolved"]),
                    circuit_196_peaks=dict(chi_v=c196["chi_v"]["gmean"], chi_h=c196["chi_h"]["gmean"], chiabs_v=c196["chiabs_v"]["gmean"], chiabs_h=c196["chiabs_h"]["gmean"], n=c196["n_resolved"]),
                    cadence_check_seed1=chk[0] if chk else None, circuit_rises=rises,
                    source="results/e4_fss_mnist28/analysis.json (the swap scout, branch scout/clln-e4-fss-mnist28 head 491e9de9, merged into this branch)"),
        part1=dict(
            rows="the circuit at (784, 3136) seeds 2 and 0 at the swap scout's dense schedule (schedule.json `mnist28_paper_nh3136_ftd`: chi every 10 to 200, every update to 330, every 10 to 400; seed 1's dense twin landed); seed 3 dense after Part 2 (beyond the brief's list, so the first row cut); every (784, 3136) circuit realization is then its dense row and the cadence-5 rows become cadence checks",
            which_196_rows_dense="none: the landed (784, 196) circuit rows' rises span 150 to 170 updates from the mean's departure (370 to 390) to the visible peak (520 to 540) at cadence 5 with 52 to 56 points in the rise (the pilot 150 at cadence 10, 26 points), above the brief's 100-update clause on every row; the (784, 3136) rows span 80 to 95 (departure 180 to 190, peak 270 to 285)",
            predictions=dict(
                connected_visible_ratio=dict(value=1.00, band=[0.98, 1.02], note="unchanged within 2 percent (the landed 1.00; the dense check moved the connected visible peak by 1.5 percent on seed 1, the same on every seed to first order)"),
                connected_hidden_ratio=dict(value=4.32, band=[4.23, 4.41], note="unchanged within 2 percent (the landed 4.32)"),
                full_hidden_ratio=dict(value=5.1, band=[3.0, 7.5], note="the swap scout's overturn clause: inside 3.0 to 7.5 keeps the own-size verdict; expected about 5.1 (the landed 4.81 with the full hidden peak at N_h 3136 up about 6 percent)"),
                full_visible_ratio=dict(value=1.19, band=[1.0, 1.9], note="expected about 1.19 (the landed 1.12 with the full visible peak at N_h 3136 up about 6 percent), inside the swap scout's own-size band"),
                dense_over_cadence5=dict(value=1.06, band=[1.02, 1.12], note="the full peaks (visible and hidden) of the dense rows over their cadence-5 twins, per seed: about 6 percent (seed 1: 1.064 and 1.066); the connected peaks within 3 percent (seed 1: 1.015)"),
                seed0=dict(note="the seed 0 dense row replaces the under-resolved cadence-10 pilot (25.8 full visible): expected at the other seeds' level, 32 to 36 full visible, 68 to 75 full hidden")),
            alternatives=["the dense rows move the full hidden ratio outside 3.0 to 7.5 or a connected ratio outside its 2 percent band: the cadence-5 readings carried a seed-dependent bias and the swap scout's own-size verdict is re-read on the dense rows alone",
                          "the dense peaks sit more than 12 percent above the cadence-5 ones on some seed: the rise at N_h 3136 is narrower than seed 1's 90 updates on that seed and the cadence-5 sampling was a coin toss there as on the plain RBM"]),
        part2=dict(
            rows="rbm_t at (784, 196) and (784, 3136): a pilot at seed 0 (RBMT_PILOT_STEPS, RBMT_PILOT_SCHEDULE: chi every 5 to 500 then 10 to 800 at N_h 3136; every 5 to 900 then 10 to 1200 at N_h 196; SVD every 10), the dense schedule from the pilot (dense_schedule_from_pilot: chi at every update from the mean's departure to 50 past the window's end), dense rows at seeds 1, 2, then 0 (the third seed, cut second); the pilot counts as a cadence-5 realization only until its seed's dense row lands",
            predictions=dict(
                connected_visible_ratio=dict(value=1.00, band=[0.90, 1.10], note="the circuit's 1.00 within 10 percent"),
                connected_hidden_ratio=dict(value=4.32, band=[3.89, 4.75], note="the circuit's 4.32 within 10 percent"),
                connected_constant=dict(value=0.28, band=[0.252, 0.308], note="each layer's connected peak over the square root of its OWN size, both layers and both shapes, within 10 percent of the circuit's 0.28 (landed 0.274 to 0.295)"),
                residual=dict(value=[1.05, 1.09], note="Part T's residual stated as the alternative reading inside the band: the matched RBM's first-transition peaks sit 5 to 9 percent ABOVE the circuit's at the same shape on planted data (results/e4_rkm_disorder/analysis.json: " + ", ".join(f"{k} {v:.3f}" for k, v in sorted(resid.items())) + "), the dynamic conductance normalization; so rbm_t's connected constant is expected at 0.29 to 0.31 and its peaks 5 to 9 percent over the circuit's, the swap RATIOS unchanged"),
                split=dict(chih_over_chi_h196=0.5, chih_over_chi_h3136=2.0, rule="sqrt(N_h / N_v), the circuit's split (0.475 and 2.036 landed); band_rel 0.2", mh_over_mv_h196=4 ** 0.25, mh_over_mv_h3136=4 ** -0.25),
                slaving=dict(value=1.0, band=[0.97, 1.03], note="chi_h / chi_v = (N_h / N_v) K^2 with K the per-spin m_h / m_v, within 3 percent (the circuit within 1.3)"),
                full_ratios=dict(chi_v=1.12, chi_h=4.81, band_v=[1.0, 1.9], band_h=[3.0, 7.5], note="the circuit's full ratios within their own-size bands (the full peaks carry the second-order N_h dependence on both machines)"),
                position=dict(w_eff_at_peak=[1.10, 1.16], tau_peak=[19, 24], first_mode=0, timing="the circuit's: the mean departs at about 190 (N_h 3136) and 370 (N_h 196) updates, the peak at about 275 and 525 (Part T: the matched RBM reproduces the circuit's cascade timing)")),
            alternatives=["(A) the matched RBM reproduces the circuit's connected ratios within 10 percent with its peaks 5 to 9 percent higher: Part T's statement transfers to real data (the temperature rule is the whole measured difference, the residual the dynamic normalization)",
                          "(B) the connected hidden ratio of rbm_t reads near 2.4 (the plain RBM's) or the constant falls outside 10 percent: the sparse mean mode of MNIST (87 percent of the pixels always off) makes the frozen normalization a different machine from the circuit's, and Part T's statement does not transfer",
                          "(C) the matched RBM's first transition follows a different mode or sits outside the pilot's window: the row is read on the mode it follows, stated"]),
        decision="Part 1 met: the circuit's connected ratios inside their 2 percent bands and the full hidden ratio inside 3.0 to 7.5 with every (784, 3136) circuit row dense; Part 2 met: rbm_t's connected ratios inside 0.90 to 1.10 and 3.89 to 4.75 and its connected constant inside 0.252 to 0.308 on both layers and shapes",
        compute=dict(lanes="CPU only, single-thread torch, CUDA hidden; ONE lane on logical core 14 (taskset -c 14); nothing on the GPU; nothing on cores 9 to 11, 25 to 27, 17, 18, 0, 2 to 6, 12, 13, 16, 22, 23, 28, 29, 7, 8, 15, 24",
                     order="Part 1 seeds 2 and 0; Part 2 pilots, schedule, dense seeds 1 and 2 on both shapes, then seed 0 on both; then the circuit's seed 3 dense",
                     budget="about 6 lane-hours: a dense circuit row at (784, 3136) 0.7 to 2 h under load (the swap scout's seed 1 took 2.0 h), a matched-RBM row a fifth, the (784, 196) rows minutes",
                     cut_order=["the circuit's seed 3 dense (beyond the brief's list)", "Part 2's third seed (seed 0 dense) at (784, 196) then (784, 3136)"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json", d["declared_at"])
    print(json.dumps(dict(part1=d["part1"]["predictions"], part2=d["part2"]["predictions"]), indent=1, default=str)[:5000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended", d["amendments"][-1]["at"])


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def realizations_of(root, origin):
    """The off-diagonal driver's `my_realizations` on any root (the swap scout's landed rows and this task's), with the origin named."""
    out = []
    for p in sorted((root / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        M_, cfg = C.load_run(d); dep = base.departures(M_, cfg)
        cur = B.curves_of(M_, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
        pf = B.peak_first(cur["u1"])
        y = cur["u1"].get("chi_first"); fin = np.where(np.isfinite(y))[0] if y is not None else np.array([])
        tag = "ftd" if d.name.endswith("_ftd") else ("pilot" if "_pilot" in d.name else "ft")
        out.append(dict(id=d.name, origin=origin, dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], tag=tag, source=tag, steps=int(M_["step"][-1]),
                        departures={b: v["step"] for b, v in dep.items()}, order=[b for _, b in sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])],
                        peak_first=pf, window=[int(cur["u1"]["step"][fin[0]]), int(cur["u1"]["step"][fin[-1]])] if fin.size else None,
                        n_chi_points=int(np.isfinite(M_["chi_u1"]).sum()), seconds=float(M_["t"][-1]), _curve=cur["u1"], _dir=str(d)))
    return out


def all_realizations():
    """The swap scout's landed rows and this task's, with the sources assigned: for a (machine, shape, seed) with a dense row (ftd) the dense
    row is the realization and the cadence-5 or cadence-10 row (ft or pilot) is its CADENCE CHECK; without a dense row the landed rule
    stands (the resolved ft or pilot row is the realization, an under-resolved one excluded). Returns the list and the cadence checks."""
    rows = realizations_of(SRC, "swap_scout") + realizations_of(ROOT, "this_task")
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["nh"], r["seed"]), {})[r["tag"]] = r
    checks = []
    for key, d in by.items():
        if "ftd" in d:
            d["ftd"]["source"] = "dense"
            for tag in ("ft", "pilot"):
                if tag in d:
                    d[tag]["source"] = "cadence_check"
                    pa, pb = d[tag]["peak_first"], d["ftd"]["peak_first"]
                    if pa and pb:
                        checks.append(dict(arm=key[0], nh=key[1], seed=key[2], coarse_tag=tag, coarse_id=d[tag]["id"], dense_id=d["ftd"]["id"], coarse_under_resolved=O.under_resolved(pa),
                                           coarse=dict(chi_peak=pa["chi_peak"], chih_peak=pa.get("chih_peak"), chiabs_peak=pa["chiabs_peak"], step_at_peak=pa["step_at_peak"], w_at_peak=pa["w_at_peak"], n_points_in_rise=pa["n_points_in_rise"]),
                                           dense=dict(chi_peak=pb["chi_peak"], chih_peak=pb.get("chih_peak"), chiabs_peak=pb["chiabs_peak"], step_at_peak=pb["step_at_peak"], w_at_peak=pb["w_at_peak"], n_points_in_rise=pb["n_points_in_rise"]),
                                           dense_over_coarse=pb["chi_peak"] / pa["chi_peak"], dense_over_coarse_hidden=(pb.get("chih_peak") / pa["chih_peak"]) if pa.get("chih_peak") and pb.get("chih_peak") else None,
                                           dense_over_coarse_connected=pb["chiabs_peak"] / pa["chiabs_peak"]))
        else:
            for tag in ("ft", "pilot"):
                if tag in d:
                    d[tag]["source"] = tag
    return rows, checks


def layer_reading(r):
    """The swap scout's layer reading (both layers' full and connected peaks inside the first transition's window, the split at the visible
    peak, the slaving identity) with the connected peaks' hidden-layer reading when the row carries it."""
    lr = M.layer_reading(r)
    if lr:
        lr["source"] = r["source"]; lr["origin"] = r["origin"]; lr["tag"] = r["tag"]; lr["id"] = r["id"]
        if "chiabs_h" in lr and lr.get("chiabs_h"):
            lr["chiabs_h_over_sqrt_nh"] = lr["chiabs_h"] / math.sqrt(r["nh"])
        lr["chiabs_v_over_sqrt_nv"] = lr["chiabs_v"] / math.sqrt(r["n_v"])
    return lr


Q = ("chi_v", "chi_h", "chiabs_v", "chiabs_h")


def table_of(rows):
    table = {}
    for r in rows:
        if r["source"] == "cadence_check":
            continue
        lr = layer_reading(r)
        if not lr:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}"
        e = table.setdefault(key, dict(dataset=r["dataset"], arm=r["arm"], nh=r["nh"], n_v=r["n_v"], N=r["N"], harmonic_mean=M.harmonic_mean(r["n_v"], r["nh"]), realizations=[]))
        e["realizations"].append(dict(seed=r["seed"], departures=r["departures"], order=r["order"], window=r["window"], **lr))
    for e in table.values():
        rs = [x for x in e["realizations"] if not x["under_resolved"]]
        e["n_under_resolved"] = len(e["realizations"]) - len(rs); e["n_resolved"] = len(rs); e["n_dense"] = sum(1 for x in rs if x["source"] == "dense")
        e["sources"] = sorted({x["source"] for x in rs})
        for q in Q:
            e[q] = O.gstats([x.get(q) for x in rs])
            e[f"{q}_over_sqrt_layer"] = (e[q]["gmean"] / math.sqrt(e["n_v"] if q.endswith("_v") else e["nh"])) if e[q] else None
        for q in ("w_v", "w_h", "w_abs_v", "w_abs_h", "step_v", "step_h", "chih_over_chi_at_peak", "mh_over_mv_at_peak", "chiabsh_over_chiabs_at_peak", "slaving_lhs", "slaving_rhs", "tau_v", "tau_h", "n_points_in_rise", "w_half", "seconds"):
            vals = [x[q] for x in rs if x.get(q) is not None]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["first_modes"] = sorted({x["first_mode"] for x in e["realizations"]})
        if e["chi_v"] and e["chi_h"]:
            e["geometric_mean_full"] = math.sqrt(e["chi_v"]["gmean"] * e["chi_h"]["gmean"])
        if e["chiabs_v"] and e["chiabs_h"]:
            e["geometric_mean_connected"] = math.sqrt(e["chiabs_v"]["gmean"] * e["chiabs_h"]["gmean"])
    return table


def cmd_analyze(a):
    rows, checks = all_realizations()
    decl = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    table = table_of(rows)
    p1 = decl.get("part1", {}).get("predictions", {}); p2 = decl.get("part2", {}).get("predictions", {})
    ratios = {}
    for arm in ARMS3:
        ea = table.get(f"{DATASET}_{arm}_nh196"); eb = table.get(f"{DATASET}_{arm}_nh3136")
        if not (ea and eb):
            continue
        rr = {q: M.ratio_of(ea[q], eb[q], q) for q in Q}
        gm = {}
        for form, qa, qb in (("full", "chi_v", "chi_h"), ("connected", "chiabs_v", "chiabs_h")):
            if ea[qa] and ea[qb] and eb[qa] and eb[qb]:
                la = 0.5 * (math.log(ea[qa]["gmean"]) + math.log(ea[qb]["gmean"])); lb = 0.5 * (math.log(eb[qa]["gmean"]) + math.log(eb[qb]["gmean"]))
                gm[form] = dict(a=math.exp(la), b=math.exp(lb), ratio=math.exp(lb - la))
        if arm == "paper":
            bands = dict(chiabs_v=p1.get("connected_visible_ratio", {}).get("band"), chiabs_h=p1.get("connected_hidden_ratio", {}).get("band"), chi_v=p1.get("full_visible_ratio", {}).get("band"), chi_h=p1.get("full_hidden_ratio", {}).get("band"))
        elif arm == "rbm_t":
            bands = dict(chiabs_v=p2.get("connected_visible_ratio", {}).get("band"), chiabs_h=p2.get("connected_hidden_ratio", {}).get("band"), chi_v=p2.get("full_ratios", {}).get("band_v"), chi_h=p2.get("full_ratios", {}).get("band_h"))
        else:
            bands = dict(chiabs_v=[1.5, 2.5], chiabs_h=[1.5, 2.5], chi_v=[1.5, 2.5], chi_h=[1.5, 2.5])
        verdicts = {}
        for q in Q:
            if rr[q] and bands.get(q):
                lo, hi = bands[q]
                verdicts[q] = dict(band=bands[q], inside=bool(lo <= rr[q]["ratio"] <= hi),
                                   sigmas_from_own_size=((rr[q]["log_ratio"] - math.log(4.0 if q.endswith("_h") else 1.0)) / rr[q]["log_se"]) if rr[q]["log_se"] else None,
                                   sigmas_from_n_based=((rr[q]["log_ratio"] - math.log(2.0)) / rr[q]["log_se"]) if rr[q]["log_se"] else None)
        ratios[arm] = dict(ratios=rr, geometric_mean=gm, verdicts=verdicts, own_size_prediction=dict(chi_v=1.0, chi_h=4.0, chiabs_v=1.0, chiabs_h=4.0), n_based_prediction=dict(chi_v=2.0, chi_h=2.0, chiabs_v=2.0, chiabs_h=2.0))
    # the matched RBM against the circuit: the connected ratios' agreement, the constant, the peaks' residual per shape
    matched = {}
    if "rbm_t" in ratios and "paper" in ratios:
        for q in Q:
            rt, rc = ratios["rbm_t"]["ratios"][q], ratios["paper"]["ratios"][q]
            if rt and rc:
                matched[f"ratio_{q}"] = dict(rbm_t=rt["ratio"], circuit=rc["ratio"], rbm_t_over_circuit=rt["ratio"] / rc["ratio"], within_10pct=bool(abs(math.log(rt["ratio"] / rc["ratio"])) <= math.log(1.1)))
        for nh in (196, 3136):
            et, ec = table.get(f"{DATASET}_rbm_t_nh{nh}"), table.get(f"{DATASET}_paper_nh{nh}")
            if et and ec:
                matched[f"peaks_nh{nh}"] = {q: dict(rbm_t=et[q]["gmean"], circuit=ec[q]["gmean"], rbm_t_over_circuit=et[q]["gmean"] / ec[q]["gmean"]) for q in Q if et[q] and ec[q]}
                matched[f"constant_nh{nh}"] = dict(rbm_t_visible=et["chiabs_v_over_sqrt_layer"], rbm_t_hidden=et["chiabs_h_over_sqrt_layer"], circuit_visible=ec["chiabs_v_over_sqrt_layer"], circuit_hidden=ec["chiabs_h_over_sqrt_layer"])
        cs = [table[f"{DATASET}_rbm_t_nh{nh}"][q] for nh in (196, 3136) for q in ("chiabs_v_over_sqrt_layer", "chiabs_h_over_sqrt_layer") if table.get(f"{DATASET}_rbm_t_nh{nh}")]
        cs = [c for c in cs if c]
        if cs:
            band = p2.get("connected_constant", {}).get("band", [0.252, 0.308])
            matched["constant"] = dict(values=cs, gmean=float(np.exp(np.mean(np.log(cs)))), min=min(cs), max=max(cs), band=band, all_inside=bool(all(band[0] <= c <= band[1] for c in cs)))
    split = {}
    for key, e in table.items():
        x = e["nh"] / e["n_v"]
        split[key] = dict(arm=e["arm"], nh=e["nh"], chih_over_chi=e["chih_over_chi_at_peak_mean"], sqrt_ratio=math.sqrt(x), mh_over_mv=e["mh_over_mv_at_peak_mean"], quarter_power=x ** -0.25,
                          slaving_lhs=e["slaving_lhs_mean"], slaving_rhs=e["slaving_rhs_mean"], slaving_ratio=(e["slaving_lhs_mean"] / e["slaving_rhs_mean"]) if e.get("slaving_rhs_mean") else None,
                          chiabsh_over_chiabs=e["chiabsh_over_chiabs_at_peak_mean"])
    # the Part 1 clauses
    clauses = {}
    if "paper" in ratios:
        rp = ratios["paper"]
        clauses["part1"] = dict(connected_visible=rp["verdicts"].get("chiabs_v"), connected_hidden=rp["verdicts"].get("chiabs_h"), full_hidden=rp["verdicts"].get("chi_h"), full_visible=rp["verdicts"].get("chi_v"),
                                dense_rows_3136=table.get(f"{DATASET}_paper_nh3136", {}).get("n_dense"), all_3136_dense=(table.get(f"{DATASET}_paper_nh3136", {}).get("sources") == ["dense"]),
                                met=bool(all(rp["verdicts"].get(q, {}).get("inside") for q in ("chiabs_v", "chiabs_h", "chi_h"))))
        cc = [c for c in checks if c["arm"] == "paper" and c["nh"] == 3136]
        clauses["part1"]["cadence"] = dict(per_seed={c["seed"]: dict(full=c["dense_over_coarse"], hidden=c["dense_over_coarse_hidden"], connected=c["dense_over_coarse_connected"], coarse_tag=c["coarse_tag"], coarse_under_resolved=c["coarse_under_resolved"]) for c in cc},
                                           band=p1.get("dense_over_cadence5", {}).get("band"),
                                           cadence5_inside=[bool(p1.get("dense_over_cadence5", {}).get("band", [0, 9])[0] <= c["dense_over_coarse"] <= p1.get("dense_over_cadence5", {}).get("band", [0, 9])[1]) for c in cc if c["coarse_tag"] == "ft"])
    if "rbm_t" in ratios:
        rt = ratios["rbm_t"]
        clauses["part2"] = dict(connected_visible=rt["verdicts"].get("chiabs_v"), connected_hidden=rt["verdicts"].get("chiabs_h"), constant=matched.get("constant"),
                                split={k: v for k, v in split.items() if "rbm_t" in k},
                                met=bool(rt["verdicts"].get("chiabs_v", {}).get("inside") and rt["verdicts"].get("chiabs_h", {}).get("inside") and matched.get("constant", {}).get("all_inside")))
    res = dict(table=table, ratios=ratios, matched=matched, split=split, cadence_checks=checks, clauses=clauses, part_q_planted_pair=M.part_q_pair(),
               realizations=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows],
               note="first-transition peaks along u1 (visible, N_v chi, paramagnet 1) and v1 (hidden, N_h chi^h); Part Q's estimator; ratios are N_h 3136 over N_h 196 at N_v 784; a seed's dense row is its realization and its coarse row the cadence check", written=utcnow())
    jdump(res, ROOT / "analysis.json")
    write_tables(res)


def f3(x, fmt="{:.3g}"):
    return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"


def write_tables(res):
    table, ratios, split, checks, matched = res["table"], res["ratios"], res["split"], res["cadence_checks"], res["matched"]
    L = [f"# The real-data swap panel with every circuit row dense and the matched RBM beside (analysis.json; written {res['written']})", "",
         "## 1. Per machine and shape (geometric mean over the resolved realizations; log sd in parentheses; sources: dense = chi at every update through the rise)", "",
         "| machine | N_v | N_h | n | sources | visible peak N_v chi [realizations] | / sqrt(N_v) | hidden peak N_h chi^h | / sqrt(N_h) | connected visible | / sqrt(N_v) | connected hidden | / sqrt(N_h) | chi^h / chi at the peak | K = m_h / m_v | w_eff at peak | tau | seconds per row |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {"paper": 0, "rbm_t": 1, "rbm_pcd": 2}
    for key, e in sorted(table.items(), key=lambda kv: (order[kv[1]["arm"]], kv[1]["nh"])):
        if not e["chi_v"]:
            L.append(f"| {ARM_NAME[e['arm']]} | {e['n_v']} | {e['nh']} | 0 | - | no resolved realization | - | - | - | - | - | - | - | - | - | - | - | - |"); continue
        vals = ", ".join(f"{v:.1f} ({x['source']}, s{x['seed']})" for v, x in zip(e["chi_v"]["values"], [x for x in e["realizations"] if not x["under_resolved"]]))
        L.append(f"| {ARM_NAME[e['arm']]} | {e['n_v']} | {e['nh']} | {e['n_resolved']} | {', '.join(e['sources'])} | {e['chi_v']['gmean']:.1f} ({f3(e['chi_v']['log_sd'], '{:.3f}')}) [{vals}] | {f3(e['chi_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chi_h'] and e['chi_h']['gmean'], '{:.1f}')} ({f3(e['chi_h'] and e['chi_h']['log_sd'], '{:.3f}')}) | {f3(e['chi_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chiabs_v'] and e['chiabs_v']['gmean'], '{:.2f}')} | {f3(e['chiabs_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chiabs_h'] and e['chiabs_h']['gmean'], '{:.2f}')} | {f3(e['chiabs_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chih_over_chi_at_peak_mean'], '{:.3f}')} | {f3(e['mh_over_mv_at_peak_mean'], '{:.3f}')} | {f3(e['w_v_mean'], '{:.3f}')} | {f3(e['tau_v_mean'], '{:.1f}')} | {f3(e['seconds_mean'], '{:.0f}')} |")
    L += ["", "## 2. The swap ratios, N_h 3136 over N_h 196 at N_v 784 (analysis.json ratios)", "",
          "| machine | quantity | peak at N_h 196 | peak at N_h 3136 | ratio | 16 to 84 | own size | N-based | declared band | inside | sigmas from own size | sigmas from N-based |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS3:
        rr = ratios.get(arm)
        if not rr:
            continue
        for q in Q:
            r = rr["ratios"][q]; v = rr["verdicts"].get(q, {})
            if r:
                L.append(f"| {ARM_NAME[arm]} | {q} | {r['a']:.2f} | {r['b']:.2f} | {r['ratio']:.2f} | {r['ratio_16_84'][0]:.2f} to {r['ratio_16_84'][1]:.2f} | {rr['own_size_prediction'][q]:.1f} | {rr['n_based_prediction'][q]:.1f} | {v.get('band', '-')} | {v.get('inside', '-')} | {f3(v.get('sigmas_from_own_size'), '{:.1f}')} | {f3(v.get('sigmas_from_n_based'), '{:.1f}')} |")
        for form, g in rr["geometric_mean"].items():
            L.append(f"| {ARM_NAME[arm]} | geometric mean of the layers ({form}) | {g['a']:.2f} | {g['b']:.2f} | {g['ratio']:.2f} | - | 2.0 | 2.0 | - | - | - | - |")
    if matched:
        L += ["", "## 3. The matched RBM against the circuit (analysis.json matched)", "", "| quantity | rbm_t | circuit | rbm_t over circuit | within 10 percent |", "|---|---|---|---|---|"]
        for q in Q:
            m = matched.get(f"ratio_{q}")
            if m:
                L.append(f"| swap ratio {q} | {m['rbm_t']:.3f} | {m['circuit']:.3f} | {m['rbm_t_over_circuit']:.3f} | {m['within_10pct']} |")
        for nh in (196, 3136):
            pk = matched.get(f"peaks_nh{nh}", {})
            for q in Q:
                if q in pk:
                    L.append(f"| peak {q} at N_h {nh} | {pk[q]['rbm_t']:.2f} | {pk[q]['circuit']:.2f} | {pk[q]['rbm_t_over_circuit']:.3f} | {abs(math.log(pk[q]['rbm_t_over_circuit'])) <= math.log(1.1)} |")
        c = matched.get("constant")
        if c:
            L.append(f"| connected constant chiabs / sqrt(N_layer), rbm_t (4 readings) | {c['min']:.3f} to {c['max']:.3f} (gmean {c['gmean']:.3f}) | 0.274 to 0.295 (landed) | - | all inside {c['band']}: {c['all_inside']} |")
    L += ["", "## 4. The layer split at the visible peak and the slaving identity (analysis.json split)", "",
          "| machine | N_h | chi^h / chi | sqrt(N_h / N_v) | K = m_h / m_v | (N_v / N_h)^(1/4) | slaving lhs | slaving rhs (N_h / N_v) K^2 | lhs over rhs | chiabsh / chiabs |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(split.items(), key=lambda kv: (order[kv[1]["arm"]], kv[1]["nh"])):
        L.append(f"| {ARM_NAME[s['arm']]} | {s['nh']} | {f3(s['chih_over_chi'], '{:.3f}')} | {s['sqrt_ratio']:.3f} | {f3(s['mh_over_mv'], '{:.3f}')} | {s['quarter_power']:.3f} | {f3(s['slaving_lhs'], '{:.3f}')} | {f3(s['slaving_rhs'], '{:.3f}')} | {f3(s['slaving_ratio'], '{:.3f}')} | {f3(s['chiabsh_over_chiabs'], '{:.3f}')} |")
    if checks:
        L += ["", "## 5. Cadence checks (analysis.json cadence_checks): a seed's coarse row against its dense row (chi at every update through the rise)", "",
              "| machine | N_h | seed | coarse row (tag) | coarse: visible / hidden / connected (points in rise) | dense: visible / hidden / connected (points in rise) | dense over coarse: visible / hidden / connected | step at peak coarse / dense | coarse under-resolved |", "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(checks, key=lambda c: (order[c["arm"]], c["nh"], c["seed"])):
            a5, dn = c["coarse"], c["dense"]
            L.append(f"| {ARM_NAME[c['arm']]} | {c['nh']} | {c['seed']} | {c['coarse_tag']} | {a5['chi_peak']:.1f} / {f3(a5['chih_peak'], '{:.1f}')} / {a5['chiabs_peak']:.2f} ({a5['n_points_in_rise']}) | {dn['chi_peak']:.1f} / {f3(dn['chih_peak'], '{:.1f}')} / {dn['chiabs_peak']:.2f} ({dn['n_points_in_rise']}) | "
                     f"{c['dense_over_coarse']:.3f} / {f3(c['dense_over_coarse_hidden'], '{:.3f}')} / {c['dense_over_coarse_connected']:.3f} | {a5['step_at_peak']} / {dn['step_at_peak']} | {c['coarse_under_resolved']} |")
    cl = res.get("clauses", {})
    if cl:
        L += ["", "## 6. The declared clauses (analysis.json clauses)", ""]
        for part, c in cl.items():
            L.append(f"- {part}: met {c.get('met')}; " + "; ".join(f"{k} inside {v.get('inside')} (band {v.get('band')})" for k, v in c.items() if isinstance(v, dict) and "inside" in v))
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); table = res["table"]; pq = res.get("part_q_planted_pair", {})
    rows, _ = all_realizations()
    panel_arms = [arm for arm in ARMS3 if any(e["arm"] == arm for e in table.values())]
    # 1. the swap panel: each layer's connected (and full) peak against its own size, one panel per machine
    for form, qv, qh, ylabel, cs in (("connected", "chiabs_v", "chiabs_h", "first-transition peak, connected within-well chi", 0.28), ("full", "chi_v", "chi_h", "first-transition peak, full chi along u1 (paramagnet 1)", 1.0)):
        fig, ax = plt.subplots(1, len(panel_arms), figsize=(5.5 * len(panel_arms), 5), squeeze=False)
        for j, arm in enumerate(panel_arms):
            x = ax[0, j]
            for key, e in table.items():
                if e["arm"] != arm or not e.get(qv):
                    continue
                for r in e["realizations"]:
                    if r["under_resolved"]:
                        continue
                    mk = "o" if r["source"] == "dense" else "."
                    x.plot(e["n_v"], r[qv], mk, color="C0", ms=5, alpha=0.5); x.plot(e["nh"], r[qh], "s" if r["source"] == "dense" else ".", color="C3", ms=5, alpha=0.5)
                x.plot(e["n_v"], e[qv]["gmean"], "o", color="C0", ms=10, mfc="none", mew=2, label="visible layer at N_v 784 (mean over seeds)" if e["nh"] == 196 else None)
                x.plot(e["nh"], e[qh]["gmean"], "s", color="C3", ms=10, mfc="none", mew=2, label="hidden layer at N_h 196 and 3136 (mean over seeds)" if e["nh"] == 196 else None)
                x.annotate(f"(784, {e['nh']})", (e["nh"], e[qh]["gmean"]), textcoords="offset points", xytext=(6, -12), fontsize=7, color="C3")
            if arm != "rbm_t":
                for k, e in pq.items():
                    if e["arm"] != arm:
                        continue
                    yv = e["chi_v"] if form == "full" else e["chiabs_v"]; yh = e["chi_h"] if form == "full" else None
                    x.plot(e["n_v"], yv, "o", color="gray", ms=8, mfc="none", label="planted data, Part Q: visible layer" if e["n_v"] == 500 else None)
                    if yh:
                        x.plot(e["nh"], yh, "s", color="gray", ms=8, mfc="none", label="planted data, Part Q: hidden layer" if e["n_v"] == 500 else None)
            Ns = np.array([100.0, 5000.0])
            x.plot(Ns, cs * np.sqrt(Ns), ":", color="k", lw=1, label=f"own-size law: {cs} sqrt(N_layer)")
            if arm == "rbm_pcd":
                for nh in (196, 3136):
                    hm = M.harmonic_mean(N_V, nh); x.axvline(hm, color="C2", ls="--", lw=0.8)
                    x.annotate(f"harmonic mean of (784, {nh}) = {hm:.0f}", (hm, 3.2 if form == "full" else 3.0), rotation=90, fontsize=7, color="C2", va="bottom")
            x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel("size of the layer the peak is read on"); x.set_ylabel(ylabel)
            x.set_title(f"{ARM_NAME[arm]}: {form} peaks", fontsize=9); x.legend(fontsize=7); x.grid(alpha=0.3, which="both")
        fig.suptitle("binarized MNIST 28x28, N_v 784, N_h 196 and 3136: every circuit row at (784, 3136) dense (big markers); the matched RBM beside the circuit and the plain RBM", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / f"swap_panel_{form}.png", dpi=130); plt.close(fig)
    # 2. the ratios against the laws, three machines
    fig, ax = plt.subplots(1, 1, figsize=(10, 4.5))
    labels = []; k = 0; colors = {"paper": "C0", "rbm_t": "C1", "rbm_pcd": "C2"}
    for arm in panel_arms:
        rr = res["ratios"].get(arm)
        if not rr:
            continue
        for q in Q:
            r = rr["ratios"][q]
            if not r:
                continue
            ax.errorbar(k, r["ratio"], yerr=[[r["ratio"] - r["ratio_16_84"][0]], [r["ratio_16_84"][1] - r["ratio"]]], fmt="o", color=colors[arm], capsize=3, label=ARM_NAME[arm] if q == "chi_v" else None)
            ax.plot(k, rr["own_size_prediction"][q], "_", color="k", ms=18, mew=2, label="own-size law" if k == 0 else None)
            ax.plot(k, rr["n_based_prediction"][q], "_", color="C3", ms=18, mew=2, label="N-based laws (harmonic mean, sqrt(N_v N_h))" if k == 0 else None)
            labels.append(f"{arm}\n{q}"); k += 1
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7); ax.set_yscale("log"); ax.set_ylabel("peak ratio, (784, 3136) over (784, 196)")
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"]); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=7)
    ax.set_title("the swap ratios on binarized MNIST 28x28 (points: measured, 16 to 84 band; the circuit with every (784, 3136) row dense)", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "ratios.png", dpi=130); plt.close(fig)
    # 3. the rises against w_eff per machine and shape, every realization (dense rows solid, coarse dotted)
    fig, ax = plt.subplots(len(panel_arms), 2, figsize=(12, 3.8 * len(panel_arms)), squeeze=False)
    for i, arm in enumerate(panel_arms):
        for j, nh in enumerate((196, 3136)):
            x = ax[i, j]
            for r in rows:
                if r["arm"] != arm or r["nh"] != nh or not r["peak_first"]:
                    continue
                c = r["_curve"]; fin = np.isfinite(c["chi_first"])
                ls = "-" if r["source"] == "dense" else ":"
                ln, = x.plot(c["w"][fin], c["chi"][fin], ls, marker="o" if r["source"] == "dense" else ".", ms=2, lw=0.9, label=f"seed {r['seed']} ({r['source']}): visible {r['peak_first']['chi_peak']:.1f}")
                if "chih" in c:
                    x.plot(c["w"][fin], c["chih"][fin], ls, marker="x", ms=2.5, lw=0.6, color=ln.get_color(), alpha=0.6, label=f"seed {r['seed']}: hidden {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            x.axvline(1.0, color="k", ls=":", lw=0.8); x.set_yscale("log"); x.set_xlim(0.7, 1.5)
            x.set_xlabel("effective coupling w_eff of the top mode"); x.set_ylabel("N_v chi (circles) and N_h chi^h (crosses)")
            x.set_title(f"{ARM_NAME[arm]}, (784, {nh}): the first transition's window (solid: dense rows; dotted: cadence 5 or 10)", fontsize=8); x.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "rises.png", dpi=130); plt.close(fig)
    # 4. the cadence checks: the circuit at (784, 3136), chi against the step, dense and coarse, per seed
    cc = [r for r in rows if r["arm"] == "paper" and r["nh"] == 3136 and r["peak_first"]]
    if cc:
        seeds = sorted({r["seed"] for r in cc})
        fig, ax = plt.subplots(1, len(seeds), figsize=(4.5 * len(seeds), 4), squeeze=False)
        for j, s in enumerate(seeds):
            x = ax[0, j]
            for r in cc:
                if r["seed"] != s:
                    continue
                c = r["_curve"]
                x.plot(c["step"], c["chi"], "o-" if r["source"] == "dense" else "s:", ms=2.5 if r["source"] == "dense" else 4, lw=0.8, label=f"{r['source']} ({r['tag']}): visible peak {r['peak_first']['chi_peak']:.1f} at step {r['peak_first']['step_at_peak']}")
                if "chih" in c:
                    x.plot(c["step"], c["chih"], "x-" if r["source"] == "dense" else "x:", ms=2.5, lw=0.6, alpha=0.6, label=f"{r['source']}: hidden peak {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            x.set_xlim(150, 400); x.set_yscale("log"); x.set_xlabel("update"); x.set_ylabel("N_v chi (circles) and N_h chi^h (crosses)"); x.set_title(f"circuit (784, 3136), seed {s}: dense against coarse", fontsize=9); x.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "cadence_checks.png", dpi=130); plt.close(fig)
    print("figures written")


def live_rows():
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-fc", "[e]4_fss_mnist28_dense.py (pilot|run) "], capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return 0


def cmd_coord(a):
    d = dict(agent="clln_edges_fss_mnist28_dense_agent",
             task="clln-edges E4 (task clln-e4-fss-mnist28-dense): the real-data swap panel with every circuit row dense and the matched RBM beside, binarized MNIST 28x28 at N_h 196 and 3136; CPU only, single-thread torch, lanes on logical cores 14, 7 and 8, no GPU process",
             proc_pattern="e4_fss_mnist28_dense.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else max(int(a.cpu), live_rows()), gpu_procs=0, gpu_note="none: CPU only by the brief", lanes="logical cores 14, 7 and 8 (7 and 8 on coordinator's message of 2026-10-29T06:27Z)"),
             granted_to_peer=dict(cpu_cores=31, gpu_procs=8, note="logical cores 14, 7, 8 only; nothing on 9-11, 25-27, 17, 18, 0, 2-6, 12, 13, 16, 22, 23, 28, 29, 15, 24"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the two follow-ups that make the paper's real-data swap panel final; about 6 lane-hours")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "declare", "schedule", "figures", "queue", "analyze"):
        sub.add_parser(name)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", default="rbm_t", choices=list(ARMS3)); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default="", help="chi schedule as until:every,..."); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS3))
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default="ftd"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
