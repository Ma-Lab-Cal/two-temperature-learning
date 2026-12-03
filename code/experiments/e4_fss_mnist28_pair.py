"""Task clln-e4-fss-mnist28-pair: the TRUE swapped real-data pair (196, 784) against (784, 196) on all three machines (RESEARCH_PLAN.md 13.1,
the RKM thread; the dense scout's follow-up 1, `results/e4_fss_mnist28_dense/` and docs/E4_PHASE.md Part AR). Everything but the shapes,
the row list and the reading is the dense scout's driver (experiments/e4_fss_mnist28_dense.py, on the swap scout's, the off-diagonal,
Bachtis, collapse and disorder drivers) installed under this task's root.

The question. The landed real-data swap panel (Parts AM and AR) fixed N_v at 784 and moved N_h (196, 3136): the harmonic mean differs by
2 between those shapes, so only the own-size law separates the layers there and the plain RBM's geometric mean grows under every law. The
pair the paper's PLANTED panel used (Part Q at (500, 2000) / (2000, 500)) has EQUAL harmonic means: under the ordinary RBM's law both of its
geometric means are equal across the swap, while the circuit's and the matched RBM's visible peaks differ by 2 (own size: 0.28 sqrt(784)
against 0.28 sqrt(196)) and their hidden peaks by 1/2. Here binarized MNIST 28x28 pooled 2x2 to 14x14 (N_v 196, the collapse scout's
`mnist14` loader: the same 600-per-class draw, threshold 0.5) at N_h 784 is run on the circuit, the temperature-matched RBM and the plain
RBM at the matched init, three realizations each at the dense cadence (chi at every update through the rise); the (784, 196) rows are the
landed ones (the swap scout's circuit and plain-RBM rows, the dense scout's matched-RBM rows), with one dense cadence check per landed
cadence-5 machine at (784, 196) beside them. The swap ratios are (784, 196) OVER (196, 784).

What is new over the dense driver (everything else is imported):
  shapes     SHAPES: m14_h784 = (mnist14, 784), m28_h196 = (mnist28, 196); the pilot lengths and cadences per (shape, arm)
  init       the plain RBM's init is the MATCHED rule on every dataset (the Bachtis setting fixes mnist14 at the collapse scout's 0.01;
             here sigma0 = 0.632 / (sqrt(196) + sqrt(784)) = 0.01506, the same number as at (784, 196) by the rule's symmetry)
  analysis   `analyze`: the (196, 784) rows here against the landed (784, 196) rows, per machine both layers' full and connected peaks,
             the swap ratios (784, 196) over (196, 784) with bands against the declared predictions, the geometric means, the layer split,
             the slaving identity, the cadence checks, the sensitivity of the ratios to the (784, 196) cadence checks, and Part Q's and
             Part T's planted pair read with the SAME estimator (the landed metrics) beside; `figures`: the paper's panel candidate (the
             planted pair above the real-data pair, one panel per machine), the ratios, the rises, the cadence checks

Commands (results under results/e4_fss_mnist28_pair/):
  setup | declare | amend | pilot --shape S --arm A | schedule | run --shape S --arm A --seed k --tag ftd | queue | analyze | figures | coord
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
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as D  # noqa: E402
from experiments import e4_rkm_offdiag as O  # noqa: E402
from experiments import e4_fss_mnist28 as M  # noqa: E402
from experiments import e4_fss_mnist28_dense as DN  # noqa: E402

EXP = "e4_fss_mnist28_pair"
ROOT = results_dir(EXP)
SRC_SWAP = results_dir("e4_fss_mnist28")                  # the swap scout's landed (784, 196) circuit and plain-RBM rows (Part AM)
SRC_DENSE = results_dir("e4_fss_mnist28_dense")           # the dense scout's landed (784, 196) matched-RBM rows (Part AR)
OFFDIAG_ROOT = results_dir("e4_rkm_offdiag")              # Part Q's planted pair (circuit, plain RBM)
DISORDER_ROOT = results_dir("e4_rkm_disorder")            # Part T's planted matched-RBM rows on the same pair
COLLAPSE_ROOT = results_dir("e4_rkm_collapse")
COORD = Path("coord/clln_edges_fss_mnist28_pair_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

SHAPES = {"m14_h784": ("mnist14", 784), "m28_h196": ("mnist28", 196)}
SIZES = {"mnist14": [784], "mnist28": [196]}
N_V = {"mnist14": 196, "mnist28": 784}
ARMS3 = ("paper", "rbm_t", "rbm_pcd")
ARM_NAME = DN.ARM_NAME
# the (196, 784) pilots: seed 0, chi every 5 over a window wide enough for either machine's timing. Part AF's (196, 784) circuit rows at
# 10x this rate peaked at update 58 (the onset time scales as 1 / rate in the paramagnet), the landed (784, 196) rows at this rate depart
# at 370 and peak at 520 (circuit, matched RBM) and 190 / 295 (plain RBM); SVD every 10
PILOT_STEPS = {("m14_h784", "paper"): 1500, ("m14_h784", "rbm_t"): 1500, ("m14_h784", "rbm_pcd"): 800}
PILOT_SCHEDULE = {("m14_h784", "paper"): [(1200, 5), (1500, 10)], ("m14_h784", "rbm_t"): [(1200, 5), (1500, 10)], ("m14_h784", "rbm_pcd"): [(600, 5), (800, 10)]}
PAIR = {"planted500": 2000, "planted2000": 500}           # the planted swap pair (Part Q, Part T)
_ORIG = {}


def install():
    """The dense scout's machinery (which installs the swap, off-diagonal, Bachtis, collapse and disorder drivers' and adds the matched-RBM
    arm) with every root moved to this task's and the shape tables replaced (never at import: the test modules share one process)."""
    if _ORIG:
        return
    DN.install()
    _ORIG.update(M_ROOT=M.ROOT, O_ROOT=O.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT, D_ROOT=D.ROOT, DN_ROOT=DN.ROOT, C_COORD=C.COORD, O_COORD=O.COORD, M_COORD=M.COORD, DN_COORD=DN.COORD,
                 SHAPES=O.SHAPES, SIZES=O.SIZES, PILOT_STEPS=O.PILOT_STEPS, PILOT_SCHEDULE=O.PILOT_SCHEDULE)
    M.ROOT = O.ROOT = B.ROOT = C.ROOT = D.ROOT = DN.ROOT = ROOT
    C.COORD = O.COORD = M.COORD = DN.COORD = COORD
    O.SHAPES = SHAPES; O.SIZES = SIZES; O.PILOT_STEPS = PILOT_STEPS; O.PILOT_SCHEDULE = PILOT_SCHEDULE


def restore():
    if not _ORIG:
        return
    M.ROOT = _ORIG["M_ROOT"]; O.ROOT = _ORIG["O_ROOT"]; B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; D.ROOT = _ORIG["D_ROOT"]; DN.ROOT = _ORIG["DN_ROOT"]
    C.COORD = _ORIG["C_COORD"]; O.COORD = _ORIG["O_COORD"]; M.COORD = _ORIG["M_COORD"]; DN.COORD = _ORIG["DN_COORD"]
    O.SHAPES = _ORIG["SHAPES"]; O.SIZES = _ORIG["SIZES"]; O.PILOT_STEPS = _ORIG["PILOT_STEPS"]; O.PILOT_SCHEDULE = _ORIG["PILOT_SCHEDULE"]
    _ORIG.clear()
    DN.restore()


def shape_of(name):
    return SHAPES[name]


def matched_sigma0(n_v, nh):
    return B.BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(nh))


def run_setting(dataset, nh, arm, tag=""):
    """The off-diagonal driver's setting (this shape's chi schedule and budget from schedule.json) with the plain RBM's init at the MATCHED
    rule on every dataset: the Bachtis setting names mnist14 in `rbm_sigma0_fixed_for` (the collapse scout's fixed 0.01 there, Part P's
    Part 4 re-runs), which would give the (196, 784) plain RBM a different init bulk from the circuit's; here sigma0 = 0.632 /
    (sqrt(N_v) + sqrt(N_h)) = 0.01506 at (196, 784), the same as the landed (784, 196) rows' by the rule's symmetry (declared)."""
    S = dict(O.run_setting(dataset, nh, arm, tag=tag))
    S["rbm_sigma0_fixed_for"] = []
    S["rbm_sigma0"] = matched_sigma0(C.DATASETS[dataset]["n_v"], nh)
    return S


def make_run(shape, arm, seed, steps=None, tag="", every=None, setting=None):
    """A circuit or plain-RBM row through the Bachtis Run, a matched-RBM row through the disorder scout's Run (the dense scout's path)."""
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, arm, tag=tag)
    if arm == "rbm_t":
        return D.Run(ds, arm, nh, seed, "cpu", S, D.get_rates(), steps=steps, tag=tag, every=every)
    return B.Run(ds, arm, nh, seed, "cpu", S, B.get_rates(), steps=steps, tag=tag, every=every)


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def data_row(name):
    Dd = C.get_data(name); S = Dd["spins"]; n_v = S.shape[1]
    mean_dir = Dd["mean"] / np.linalg.norm(Dd["mean"]); ce = Dd["cov_eig"]
    return dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(S.mean(0)).mean()),
                mean_norm_over_sqrt_nv=float(np.linalg.norm(Dd["mean"]) / math.sqrt(n_v)), cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)),
                chi_data_nv=[float(mean_dir @ np.cov(S.T) @ mean_dir)] + [float(ce[b]) for b in range(base.K_MODES)],
                mean_vs_cov_modes=np.abs(mean_dir @ Dd["cov_modes"][:, :base.K_MODES + 1]).tolist(),
                mean_mode_ipr=float((mean_dir ** 4).sum()), mean_mode_n_ipr=float(n_v * (mean_dir ** 4).sum()),
                label_counts=np.bincount(Dd["labels"]).tolist() if "labels" in Dd else None, threshold=C.MNIST_THRESHOLD)


def cmd_setup(a):
    """The rates (the dense scout's file: 0.1x the collapse scout's sized rates, the matched RBM at the circuit's), the schedule file (the
    landed keys plus the dense keys of the (784, 196) cadence checks from the landed pilots) and the data (mnist14 and mnist28 rebuilt under
    this root by the collapse scout's loader and checked against the collapse and Bachtis scouts' reports)."""
    (ROOT / "pilots").mkdir(parents=True, exist_ok=True); (ROOT / "data").mkdir(parents=True, exist_ok=True); (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    r = jload(SRC_DENSE / "rates.json")
    r["_rule"] = "the dense scout's rates (0.1 x the collapse scout's sized rates, the matched RBM at the circuit's); mnist14 at the same numbers as mnist28 (the collapse scout's sized rate is one number on every MNIST set)"
    jdump(r, ROOT / "rates.json")
    sch = jload(SRC_DENSE / "pilots" / "schedule.json")
    sp = O.schedule_path()
    cur = jload(sp) if sp.exists() else {}
    cur.update({k: v for k, v in sch.items() if k not in cur})
    # the dense cadence checks at (784, 196): the dense schedule from the LANDED pilots of the circuit and the plain RBM
    for arm in ("paper", "rbm_pcd"):
        key = f"mnist28_{arm}_nh196_ftd"
        p = SRC_SWAP / "pilots" / f"mnist28_{arm}_nh196.json"
        if key not in cur and p.exists():
            pr = jload(p)
            d = DN.dense_schedule_from_pilot(pr["peak_first"], pr["departures"], pr["steps"]); d["pilot"] = f"results/e4_fss_mnist28/pilots/{p.name}"
            d["note"] = "dense cadence check at (784, 196): chi at every update from the mean's departure to 50 past the window's end, from the swap scout's landed pilot (outside the means)"
            cur[key] = d
    jdump(cur, sp)
    rep = {name: data_row(name) for name in ("mnist14", "mnist28")}
    for name, src in (("mnist14", COLLAPSE_ROOT / "data" / "data_report.json"), ("mnist28", results_dir("e4_rkm_bachtis") / "data" / "data_report.json")):
        if src.exists():
            bd = jload(src).get(name, {}); row = rep[name]
            rep[f"_check_{name}"] = dict(source=str(src), landed_top3=bd.get("cov_eig_top8", [])[:3], here_top3=row["cov_eig_top8"][:3], landed_frac_on=bd.get("frac_on"), here_frac_on=row["frac_on"],
                                        equal=bool(np.allclose(bd.get("cov_eig_top8", [])[:3], row["cov_eig_top8"][:3], rtol=1e-9)) if bd else None)
    jdump(rep, ROOT / "data" / "data_report.json")
    print("setup done", ROOT, "datasets", sorted(C.DATASETS), "arms", sorted(C.ARMS))
    print(json.dumps({k: v for k, v in rep.items() if k.startswith("_check")}, indent=1))
    print("sigma0 matched at (196, 784):", matched_sigma0(196, 784), "at (784, 196):", matched_sigma0(784, 196))


def cmd_pilot(a):
    """A pilot at (196, 784): seed 0, the wide cadence-5 window, SVD every 10; records the departures, the first-transition peak and window
    and the dense schedule it implies (pilots/<dataset>_<arm>_nh<nh>.json)."""
    ds, nh = shape_of(a.shape)
    steps = a.steps or PILOT_STEPS[(a.shape, a.arm)]
    sched = [tuple(int(x) for x in part.split(":")) for part in a.schedule.split(",")] if a.schedule else PILOT_SCHEDULE[(a.shape, a.arm)]
    S = run_setting(ds, nh, a.arm); S["chi_schedule"] = [(min(u, steps), e) for u, e in sched]; S["chi_every"] = 10
    r = make_run(a.shape, a.arm, a.seed, steps=steps, tag="pilot" + a.tag, every=10, setting=S)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()
    rec = dict(shape=a.shape, dataset=ds, arm=a.arm, nh=nh, n_v=r.n_v, N=r.N, seed=a.seed, steps=steps, rate=r.rate, chi_schedule=S["chi_schedule"], rbm_sigma0=S["rbm_sigma0"], **O.pilot_record(r, steps))
    if rec["peak_first"]:
        rec["implied_ftd"] = DN.dense_schedule_from_pilot(rec["peak_first"], rec["departures"], steps)
        dep = rec["departures"][0]; rec["rise_span_updates"] = (rec["peak_first"]["step_at_peak"] - dep) if dep else None
    p = ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}{('_' + a.tag) if a.tag else ''}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    """The dense schedules of the (196, 784) rows from their pilots (schedule.json keys `mnist14_<arm>_nh784_ftd`); idempotent, never
    overwrites a key already present. Every (196, 784) row takes the dense cadence (declared: the rows cost minutes, the dense scout's
    lesson ii), so the brief's 'dense where the rise is fast' clause is met on every row whatever its rise span."""
    sp = O.schedule_path(); out = jload(sp) if sp.exists() else {}
    for p in sorted((ROOT / "pilots").glob("mnist14_*_nh*.json")):
        r = jload(p)
        if not r.get("peak_first") or "_" in p.stem.split("_nh")[1]:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ftd"
        if key in out:
            print("kept", key, json.dumps(out[key])); continue
        sch = DN.dense_schedule_from_pilot(r["peak_first"], r["departures"], r["steps"]); sch["pilot"] = p.name
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, sp)


def cmd_run(a):
    """A row; a dense row whose schedule key is missing writes the schedule from its shape's pilot when the pilot record exists."""
    ds, nh = shape_of(a.shape)
    key = f"{ds}_{a.arm}_nh{nh}" + (f"_{a.tag}" if a.tag else "")

    def have():
        return O.schedule_path().exists() and key in jload(O.schedule_path())
    if a.tag and not have() and (ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}.json").exists():
        cmd_schedule(a)
    if a.tag and not have():
        print("no schedule for", key); sys.exit(3)
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """The lane's lines in the declared order: per machine (the circuit, the matched RBM, the plain RBM) the pilot, the schedule and the
    dense rows at seeds 1 and 2; then the third seed (0, dense) per machine; then the two (784, 196) dense cadence checks (seed 1)."""
    rows = []
    for arm in ARMS3:
        rows += [f"pilot --shape m14_h784 --arm {arm}", "schedule", f"run --shape m14_h784 --arm {arm} --seed 1 --tag ftd", f"run --shape m14_h784 --arm {arm} --seed 2 --tag ftd"]
    for arm in ARMS3:
        rows.append(f"run --shape m14_h784 --arm {arm} --seed 0 --tag ftd")
    rows += ["run --shape m28_h196 --arm paper --seed 1 --tag ftd", "run --shape m28_h196 --arm rbm_pcd --seed 1 --tag ftd"]
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def landed_784_196():
    """The landed (784, 196) readings (the dense scout's analysis.json table: the circuit and plain RBM from the swap scout's four
    realizations, the matched RBM from the dense scout's three dense rows)."""
    an = jload(SRC_DENSE / "analysis.json")["table"]; out = {}
    for arm in ARMS3:
        e = an[f"mnist28_{arm}_nh196"]
        out[arm] = dict(n=e["n_resolved"], sources=e["sources"], chi_v=e["chi_v"]["gmean"], chi_h=e["chi_h"]["gmean"], chiabs_v=e["chiabs_v"]["gmean"], chiabs_h=e["chiabs_h"]["gmean"],
                        c_abs_v=e["chiabs_v_over_sqrt_layer"], c_abs_h=e["chiabs_h_over_sqrt_layer"], c_v=e["chi_v_over_sqrt_layer"], c_h=e["chi_h_over_sqrt_layer"],
                        chih_over_chi=e["chih_over_chi_at_peak_mean"], mh_over_mv=e["mh_over_mv_at_peak_mean"], chiabsh_over_chiabs=e["chiabsh_over_chiabs_at_peak_mean"],
                        w_at_peak=e["w_v_mean"], tau=e["tau_v_mean"], step_at_peak=e["step_v_mean"], geometric_mean_full=e.get("geometric_mean_full"), geometric_mean_connected=e.get("geometric_mean_connected"),
                        log_se=dict(chi_v=e["chi_v"]["log_se"], chi_h=e["chi_h"]["log_se"], chiabs_v=e["chiabs_v"]["log_se"], chiabs_h=e["chiabs_h"]["log_se"]))
    return out


def cmd_declare(a):
    consts = M.real_data_constants()                       # Part AF's circuit rows at the 10x rate (incl. (196, 784)) and Part P's diagonal
    af = consts["(196, 784)"]
    L = landed_784_196()
    c_abs_real = 0.28                                       # the dense scout's real-data constant 0.27 to 0.30 per sqrt(N_layer) at this rate (five layer readings)
    # the plain RBM's split by the local susceptibilities: Part Q's planted pair (chi^h / chi 1.197 at ratio 4, 0.829 at 1/4) and the landed
    # mnist28 rows (0.819 at 1/4, 1.156 at 4); the geometric mean of the layers equal across the swap under the harmonic-mean law
    rbm_split_196_784 = 1.18; rbm_split_784_196 = L["rbm_pcd"]["chih_over_chi"]
    rbm_gm_full = L["rbm_pcd"]["geometric_mean_full"]; rbm_gm_abs = L["rbm_pcd"]["geometric_mean_connected"]
    rbm_abs_split_784_196 = L["rbm_pcd"]["chiabsh_over_chiabs"]; rbm_abs_split_196_784 = 1.17
    pq = jload(OFFDIAG_ROOT / "first_transition.json")["table"]
    pq_ratio = {arm: dict(chi_v=pq[f"planted2000_{arm}_nh500"]["chi_peak"]["gmean"] / pq[f"planted500_{arm}_nh2000"]["chi_peak"]["gmean"],
                          chi_h=pq[f"planted2000_{arm}_nh500"]["chih_peak_mean"] / pq[f"planted500_{arm}_nh2000"]["chih_peak_mean"],
                          chiabs_v=pq[f"planted2000_{arm}_nh500"]["chiabs_peak_mean"] / pq[f"planted500_{arm}_nh2000"]["chiabs_peak_mean"]) for arm in ("paper", "rbm_pcd")}
    d = dict(
        declared_at=utcnow(), task="clln-e4-fss-mnist28-pair",
        base="the dense scout's declaration results/e4_fss_mnist28_dense/declared.json (and through it the swap scout's and the disorder scout's) for every clause not restated here: the machines (the binarized Kirchhoff machine on the lockstep cells, beta 0.1, v0 1 V, leak 1e-4 S, init N(0, 1e-3 S); the temperature-matched probit RBM rbm_t with the conductance normalization frozen at its init mean, the circuit's init, rate and clip; the plain RBM at the matched init sigma0 = 0.632 / (sqrt(N_v) + sqrt(N_h))), the published one-sided contrastive local rule (PCD-1, minibatch 64) on every parameter, the rates (results/e4_fss_mnist28_pair/rates.json: 1.275e-6 circuit and matched RBM, 1.594e-5 plain RBM), Part Q's first-transition estimator (first_window / peak_first: the window along u1 from the mode's alignment to the first collapse of chi after its first prominent peak; the full and connected peaks of both layers, 128 chains x 300 sweeps; the under-resolved rule)",
        question="does Part Q's planted swap pair read the same on real data: on the TRUE swapped pair (196, 784) / (784, 196), whose harmonic means are equal (313.6 both), do the circuit's and the matched RBM's visible connected peaks differ by 2 (own size) and their hidden peaks by 1/2, while the plain RBM's geometric means over the layers are equal across the swap",
        data=dict(mnist14="binarized MNIST 28x28 pooled 2x2 to 14x14 (N_v 196): the collapse scout's loader (pixels / 255 area-pooled, threshold 0.5 to +-1), the class-balanced 600-per-class draw of the training pool with numpy default_rng(4242); rebuilt under this root and checked against the collapse scout's data report (data/data_report.json)",
                  mnist28="the landed (784, 196) rows' set (the Bachtis scout's draw, the same seed and threshold)",
                  pooling_note="the 2x2 pooling changes the data's mean mode (the on-fraction and the mean mode's participation ratio), so the connected constant may move between the two members of the pair; Part AF's (196, 784) rows (at 10x this rate) are read first (below)"),
        shapes={k: dict(dataset=v[0], n_v=N_V[v[0]], nh=v[1], N_bachtis=math.sqrt(N_V[v[0]] * v[1]), harmonic_mean=M.harmonic_mean(N_V[v[0]], v[1])) for k, v in SHAPES.items()},
        rows=dict(new="(196, 784) on the circuit (paper), the matched RBM (rbm_t) and the plain RBM (rbm_pcd): a pilot at seed 0 (PILOT_STEPS, PILOT_SCHEDULE: chi every 5 to 1200 then 10 to 1500 on the circuit and the matched RBM, every 5 to 600 then 10 to 800 on the plain RBM; SVD every 10), the dense schedule from the pilot (dense_schedule_from_pilot: chi at every update from the mean's departure to 50 past the window's end), dense rows at seeds 1, 2, then 0 (the third seed; the pilot is seed 0's cadence check once its dense row lands, else its realization if resolved); EVERY (196, 784) row dense whatever its rise span (the rows cost minutes: the brief's 'dense where the rise is fast' clause is met a fortiori)",
                  landed="(784, 196): the circuit and the plain RBM from the swap scout (results/e4_fss_mnist28/runs: the pilot at seed 0 and the cadence-5 ft rows at seeds 1 to 3, four realizations, Part AM), the matched RBM from the dense scout (results/e4_fss_mnist28_dense/runs: three dense rows at seeds 0 to 2, Part AR); their numbers below are the dense scout's analysis.json table and are NOT re-run",
                  cadence_checks="one dense row at (784, 196), seed 1, for the circuit and for the plain RBM (schedule keys mnist28_<arm>_nh196_ftd from the landed pilots), OUTSIDE the means: the landed cadence-5 rows stay the realizations so the pair is read against the landed numbers; the ratios re-read with the dense rows substituted are reported beside as a sensitivity line",
                  init_note="the plain RBM at (196, 784) takes the matched init sigma0 = 0.632 / (sqrt(196) + sqrt(784)) = {:.5f} (run_setting clears the Bachtis setting's rbm_sigma0_fixed_for = ['mnist14'], under which Part P's mnist14 re-runs kept the collapse scout's fixed 0.01); by the rule's symmetry it is the landed (784, 196) rows' number".format(matched_sigma0(196, 784))),
        estimator="the dense scout's: Part Q's first-transition window along u1 (the mean mode on MNIST), inside it the peak of N_v chi along u1 (full visible), of the connected within-well chiabs, of N_h chi^h along v1 (full hidden) and of chiabsh; w_eff and tau at the peak; chi^h / chi and K = m_h / m_v (per spin) at the visible peak's checkpoint; geometric means over the resolved realizations with the log standard error; the swap ratios are (784, 196) OVER (196, 784) with the 16 to 84 band from the propagated log standard error",
        read_before_the_rows=dict(
            part_af_196_784=dict(source=af["source"], n=af["n"], c_abs_v=af["c_abs_v"], c_abs_h=af["c_abs_h"], c_v=af["c_v"], c_h=af["c_h"], chiabs_v=af["chiabs_v"], chiabs_h=af["chiabs_h"], chi_v=af["chi_v"], chi_h=af["chi_h"],
                                 chih_over_chi=af["chih_over_chi"], mh_over_mv=af["mh_over_mv"], w_at_peak=af["w_at_peak"], step_at_peak=af["step_at_peak"],
                                 note="Part AF's (196, 784) circuit rows at the collapse scout's rate 1.275e-5 (10x this task's) with chi every 2 to 100 updates then 5: the connected constant {:.3f} (visible) and {:.3f} (hidden) per sqrt(N_layer), the full constants {:.2f} / {:.2f}; the swap scout read 0.277 over Part AF's (49, 196) and (196, 784) rows and the dense scout 0.27 to 0.30 on the mnist28 rows at this rate (the constant moved under 5 percent with the 10x rate change on the connected observable)".format(af["c_abs_v"], af["c_abs_h"], af["c_v"], af["c_h"])),
            landed_784_196=L,
            part_q_planted_ratios_2000_500_over_500_2000=pq_ratio,
            part_q_source="results/e4_rkm_offdiag/first_transition.json (Part Q: the circuit's visible full ratio 1.64, connected 2.06, hidden full 0.38; the plain RBM's 1.34 / 1.26 / 0.93)"),
        predictions=dict(
            circuit=dict(
                law="each layer's connected peak follows its OWN size with the real-data constant {:.2f} sqrt(N_layer): at (196, 784) the visible connected peak {:.2f} and the hidden {:.2f}, against the landed (784, 196) {:.2f} / {:.2f}".format(c_abs_real, c_abs_real * 14, c_abs_real * 28, L["paper"]["chiabs_v"], L["paper"]["chiabs_h"]),
                connected_visible_ratio=dict(value=2.0, band=[1.7, 2.3], note="(784, 196) over (196, 784); own size 2 = sqrt(784 / 196) within 15 percent; the N-based laws (equal harmonic means, equal sqrt(N_v N_h)) say 1.0"),
                connected_hidden_ratio=dict(value=0.5, band=[0.435, 0.575], note="own size 1/2 within 15 percent; the N-based laws say 1.0"),
                connected_constant=dict(value=c_abs_real, band=[0.25, 0.31], note="each layer's connected peak over sqrt(its own size) at (196, 784), both layers, within 10 percent of the real-data constant (Part AF's {:.3f} / {:.3f} there at 10x the rate; the landed (784, 196) {:.3f} / {:.3f})".format(af["c_abs_v"], af["c_abs_h"], L["paper"]["c_abs_v"], L["paper"]["c_abs_h"])),
                full_visible_ratio=dict(value=1.85, band=[1.5, 2.3], note="own size 2 to first order; the full peak's constant carries a weak second-order dependence on the OTHER layer (Part Q's N_h^0.10, the dense scout's N_h^0.08: the (196, 784) member has the larger N_h, so its visible full constant sits a little above the (784, 196) member's 1.04 and the ratio a little under 2); Part Q's planted pair read 1.64 here"),
                full_hidden_ratio=dict(value=0.45, band=[0.35, 0.62], note="own size 1/2 to first order with the same second-order term in the other direction (Part Q's planted pair 0.38)"),
                geometric_mean_ratio=dict(full=0.9, connected=1.0, band=[0.8, 1.2], note="sqrt(2 x 1/2) = 1 under own size; the N-based laws also 1 on this pair (equal harmonic means): the geometric mean is not a test on the true swapped pair, the per-layer ratios are"),
                split=dict(chih_over_chi_196_784=2.0, rule="sqrt(N_h / N_v) (the landed 0.475 at (784, 196), Part AF's 2.03 at (196, 784), Part Q's 2.06 at ratio 4)", band_rel=0.2, mh_over_mv_196_784=4 ** -0.25, mh_rule="(N_v / N_h)^(1/4) = 0.707 (the landed 1.370 at (784, 196); the slaving identity chi_h / chi_v = (N_h / N_v) K^2 within 3 percent)"),
                position=dict(w_eff_at_peak=[1.10, 1.16], tau_peak=[19, 26], first_mode=0, timing="the mean departs and peaks at about the (784, 196) rows' updates (370 / 520) to within a factor 1.5 (Part AF's shape dependence at a fixed N_v is 0.66x at ratio 4 against the diagonal; the pair's members have the same N = 392 and the same rate)")),
            matched_rbm=dict(
                law="the circuit's (Part T, Part AR: the per-layer temperature rule is the whole measured difference at the first transition)",
                connected_visible_ratio=dict(value=2.0, band=[1.7, 2.3]), connected_hidden_ratio=dict(value=0.5, band=[0.435, 0.575]), connected_constant=dict(value=c_abs_real, band=[0.25, 0.31]),
                full_visible_ratio=dict(value=1.85, band=[1.5, 2.3]), full_hidden_ratio=dict(value=0.45, band=[0.35, 0.62]),
                agreement_with_circuit=dict(connected_ratios_within=0.10, peaks_within=0.10, note="rbm_t's connected swap ratios within 10 percent of the circuit's and its peaks at (196, 784) within 10 percent of the circuit's (the dense scout: 0.5 percent on the ratios, 1 to 3.5 percent on the peaks at (784, 196) and (784, 3136))"),
                split=dict(chih_over_chi_196_784=2.0, band_rel=0.2, mh_over_mv_196_784=4 ** -0.25), position=dict(w_eff_at_peak=[1.10, 1.16], tau_peak=[19, 27], first_mode=0)),
            plain_rbm=dict(
                law="both layers follow the harmonic mean 2 N_v N_h / (N_v + N_h) = 313.6 on BOTH members of the pair, so the geometric mean over the layers of the peaks is equal across the swap; the layers split by the local susceptibilities (Part Q: chi^h / chi 1.20 at ratio 4 and 0.83 at 1/4; the landed mnist28 rows 0.819 at 1/4 and 1.156 at 4)",
                geometric_mean_ratio=dict(full=1.0, connected=1.0, band=[0.87, 1.15], note="(784, 196) over (196, 784) within 15 percent (the swap scout's original clause, which the fixed-N_v pair could not test); Part Q's planted pair read sqrt(1.34 x 0.93) = 1.12 (full)"),
                split_196_784=dict(chih_over_chi=rbm_split_196_784, band_rel=0.2, chiabsh_over_chiabs=rbm_abs_split_196_784, note="the local-susceptibility split: about 1.16 to 1.20 at ratio 4 (the landed (784, 3136) 1.156 at the same ratio; Part Q's 1.197)"),
                full_visible_ratio=dict(value=float(math.sqrt(rbm_split_196_784 / rbm_split_784_196)), band=[1.05, 1.5], note="the geometric mean equal and the split by the local susceptibilities: sqrt(split(196, 784) / split(784, 196)) = sqrt(1.18 / {:.3f}) = {:.2f}; Part Q's planted pair 1.34".format(rbm_split_784_196, math.sqrt(rbm_split_196_784 / rbm_split_784_196))),
                full_hidden_ratio=dict(value=float(math.sqrt(rbm_split_784_196 / rbm_split_196_784)), band=[0.67, 0.95], note="the inverse; Part Q's planted pair 0.93"),
                connected_visible_ratio=dict(value=float(math.sqrt(rbm_abs_split_196_784 / rbm_abs_split_784_196)), band=[1.05, 1.5], note="sqrt(1.17 / {:.3f}); Part Q's planted connected visible 1.26".format(rbm_abs_split_784_196)),
                connected_hidden_ratio=dict(value=float(math.sqrt(rbm_abs_split_784_196 / rbm_abs_split_196_784)), band=[0.67, 0.95]),
                predicted_peaks_196_784=dict(chi_v=rbm_gm_full / math.sqrt(rbm_split_196_784), chi_h=rbm_gm_full * math.sqrt(rbm_split_196_784), chiabs_v=rbm_gm_abs / math.sqrt(rbm_abs_split_196_784), chiabs_h=rbm_gm_abs * math.sqrt(rbm_abs_split_196_784),
                                             note="from the landed (784, 196) geometric means {:.2f} (full) and {:.2f} (connected) and the predicted split".format(rbm_gm_full, rbm_gm_abs)),
                own_size_alternative=dict(connected_visible_ratio=2.0, connected_hidden_ratio=0.5, note="would be the circuit's law on the plain RBM, against Part Q and Part AM"),
                position=dict(w_eff_at_peak=[1.12, 1.20], tau_peak=[19, 24], first_mode=0)),
            cadence_checks=dict(dense_over_cadence5_784_196=dict(value=1.02, band=[1.0, 1.06], note="the (784, 196) rises span 150 to 200 updates at cadence 5 (52 to 56 points on the circuit), so the dense row of the same seed is expected within 2 percent on the connected peaks and 6 on the full ones (the dense scout: 1.5 to 4 and 6 to 13 percent on the 90-update rise at (784, 3136))"),
                                sensitivity=dict(note="the swap ratios re-read with the dense (784, 196) rows substituted for their seed's cadence-5 row move by less than the ratios' 16 to 84 band (about 4 percent)"))),
        alternatives=["(A) the laws transfer with the swap: the circuit's and the matched RBM's connected ratios inside 1.7 to 2.3 and 0.435 to 0.575 with the constant inside 0.25 to 0.31 on both layers at (196, 784), the plain RBM's geometric means inside 0.87 to 1.15 with the local-susceptibility split: Part Q's planted panel reads the same on real data",
                      "(B) the pooling moves the constant: the circuit's connected ratios hold inside their bands (the law) but the (196, 784) constant falls outside 0.25 to 0.31 on both layers (the 14x14 mean mode's participation ratio differs from the 28x28 one's; Part AC and Part AK: the constant is the pattern's participation ratio): read the constant per member and state the ratio against the constants' ratio",
                      "(C) a law fails: the circuit's connected visible ratio reads near 1 (the layers follow a common N on real data when the harmonic means are equal) or the plain RBM's geometric mean ratio falls outside 0.87 to 1.15 (the RBM's layers do not follow the harmonic mean on real data; Part Q's planted 1.12 would then be a trend, not noise)",
                      "(D) the first transition does not follow the mean mode on the 14x14 set (first_mode not 0): the row is read on the mode it follows, stated"],
        decision="met when the circuit's connected ratios sit inside 1.7 to 2.3 (visible) and 0.435 to 0.575 (hidden), the matched RBM's within 10 percent of the circuit's, and the plain RBM's geometric mean ratios (full and connected) inside 0.87 to 1.15; each ratio read against its 16 to 84 band (three dense realizations at (196, 784), the landed four or three at (784, 196): a log standard error of about 0.03 to 0.05)",
        compute=dict(lanes="CPU only, single-thread torch, CUDA hidden; ONE lane on logical core 14 (taskset -c 14); nothing on the GPU; nothing on cores 9 to 11, 25 to 27, 17, 18, 0, 2 to 6, 12, 13, 22 to 24, 28, 29, 7, 8; the coordinator file refreshed every 30 min",
                     order="the circuit (pilot, schedule, dense seeds 1 and 2), the matched RBM (the same), the plain RBM (the same), then seed 0 dense on each machine, then the two (784, 196) cadence checks",
                     budget="about 1.5 to 2 lane-hours: a (196, 784) row has N 392 like the landed (784, 196) rows (results/e4_fss_mnist28/bench.json: 0.007 s per update, 1.4 s per chi checkpoint on the circuit, 0.4 on the plain RBM), so a pilot of 1500 updates with 270 checkpoints is about 7 min and a dense row with 250 to 400 checkpoints 6 to 10 min; the matched RBM about the circuit's cost at this N; the cadence checks 3 and 7 min",
                     cut_order=["the (784, 196) cadence checks", "the third seed (0 dense) of the plain RBM, then of the matched RBM, then of the circuit"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json", d["declared_at"])
    print(json.dumps(d["predictions"], indent=1, default=str)[:7000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended", d["amendments"][-1]["at"])


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def gather():
    """The pair's realizations with their sources: (784, 196) from the landed roots (the swap scout's circuit and plain-RBM rows: the pilot
    and the ft rows are the realizations; the dense scout's matched-RBM dense rows the realizations, its pilots cadence checks), the
    (196, 784) rows from this root (a seed's dense row its realization, its pilot the cadence check), and this task's dense (784, 196)
    rows as cadence checks of the landed cadence-5 rows of the same seed (outside the means). Returns the rows and the checks."""
    rows = [r for r in DN.realizations_of(SRC_SWAP, "swap_scout") if r["nh"] == 196 and r["dataset"] == "mnist28"]
    rows += [r for r in DN.realizations_of(SRC_DENSE, "dense_scout") if r["nh"] == 196 and r["dataset"] == "mnist28"]
    rows += DN.realizations_of(ROOT, "this_task")
    by = {}
    for r in rows:
        by.setdefault((r["arm"], r["dataset"], r["nh"], r["seed"]), {}).setdefault(r["tag"], []).append(r)
    checks = []

    def check(coarse, dense):
        pa, pb = coarse["peak_first"], dense["peak_first"]
        if pa and pb:
            checks.append(dict(arm=coarse["arm"], dataset=coarse["dataset"], n_v=coarse["n_v"], nh=coarse["nh"], seed=coarse["seed"], coarse_tag=coarse["tag"], coarse_id=coarse["id"], coarse_origin=coarse["origin"], dense_id=dense["id"],
                               coarse_under_resolved=O.under_resolved(pa),
                               coarse=dict(chi_peak=pa["chi_peak"], chih_peak=pa.get("chih_peak"), chiabs_peak=pa["chiabs_peak"], chiabsh_peak=pa.get("chiabsh_peak"), step_at_peak=pa["step_at_peak"], w_at_peak=pa["w_at_peak"], n_points_in_rise=pa["n_points_in_rise"]),
                               dense=dict(chi_peak=pb["chi_peak"], chih_peak=pb.get("chih_peak"), chiabs_peak=pb["chiabs_peak"], chiabsh_peak=pb.get("chiabsh_peak"), step_at_peak=pb["step_at_peak"], w_at_peak=pb["w_at_peak"], n_points_in_rise=pb["n_points_in_rise"]),
                               dense_over_coarse=pb["chi_peak"] / pa["chi_peak"], dense_over_coarse_hidden=(pb.get("chih_peak") / pa["chih_peak"]) if pa.get("chih_peak") and pb.get("chih_peak") else None,
                               dense_over_coarse_connected=pb["chiabs_peak"] / pa["chiabs_peak"], dense_over_coarse_connected_hidden=(pb.get("chiabsh_peak") / pa["chiabsh_peak"]) if pa.get("chiabsh_peak") and pb.get("chiabsh_peak") else None))
    for (arm, ds, nh, seed), d in by.items():
        if ds == "mnist28":                                 # the landed (784, 196) shape
            landed = [r for t in ("ft", "pilot", "ftd") for r in d.get(t, []) if r["origin"] != "this_task"]
            mine = [r for r in d.get("ftd", []) if r["origin"] == "this_task"]
            if arm == "rbm_t":
                for r in landed:
                    r["source"] = "dense" if r["tag"] == "ftd" else "cadence_check"
            else:
                for r in landed:
                    r["source"] = "landed_" + r["tag"]
            for r in mine:
                r["source"] = "cadence_check"
                for c in landed:
                    if c["tag"] in ("ft", "pilot"):
                        check(c, r)
        else:                                               # (196, 784), this task's rows
            dense = d.get("ftd", []); pilots = d.get("pilot", [])
            for r in dense:
                r["source"] = "dense"
            for r in pilots:
                if dense:
                    r["source"] = "cadence_check"; check(r, dense[0])
                else:
                    r["source"] = "pilot"
    return rows, checks


def planted_pair():
    """Part Q's (circuit, plain RBM) and Part T's (matched RBM) planted swap pair (500, 2000) / (2000, 500) read from the landed metrics with
    THIS task's estimator and layer reading (the pilot and the ft rows of each shape, the under-resolved excluded, as those scouts counted
    them), so the planted panel beside the real one carries both layers' connected peaks."""
    rows = []
    for root, origin, arms in ((OFFDIAG_ROOT, "part_q", ("paper", "rbm_pcd")), (DISORDER_ROOT, "part_t", ("rbm_t",))):
        for r in DN.realizations_of(root, origin):
            if r["arm"] in arms and r["dataset"] in PAIR and r["nh"] == PAIR[r["dataset"]] and r["tag"] in ("ft", "pilot") and not r["id"].endswith("_full"):
                r["source"] = r["tag"]; rows.append(r)
    return rows


Q = DN.Q


def ratios_of(table, key_a, key_b, arm):
    """The swap ratios b over a per quantity plus the geometric means of the layers (full and connected)."""
    ea, eb = table.get(key_a), table.get(key_b)
    if not (ea and eb):
        return None
    rr = {q: M.ratio_of(ea[q], eb[q], q) for q in Q}
    gm = {}
    for form, qa, qb in (("full", "chi_v", "chi_h"), ("connected", "chiabs_v", "chiabs_h")):
        if ea[qa] and ea[qb] and eb[qa] and eb[qb]:
            la = 0.5 * (math.log(ea[qa]["gmean"]) + math.log(ea[qb]["gmean"])); lb = 0.5 * (math.log(eb[qa]["gmean"]) + math.log(eb[qb]["gmean"]))
            se = 0.5 * math.sqrt(sum((e[q]["log_se"] or 0) ** 2 for e in (ea, eb) for q in (qa, qb)))
            gm[form] = dict(a=math.exp(la), b=math.exp(lb), ratio=math.exp(lb - la), log_se=se, ratio_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)])
    return dict(arm=arm, a=key_a, b=key_b, ratios=rr, geometric_mean=gm)


def verdicts_of(rr, pred, arm):
    """Each ratio and geometric mean against the declared band; the own-size and the N-based (equal harmonic means: 1) predictions."""
    own = dict(chi_v=2.0, chi_h=0.5, chiabs_v=2.0, chiabs_h=0.5); nb = dict(chi_v=1.0, chi_h=1.0, chiabs_v=1.0, chiabs_h=1.0)
    bands = {}
    if arm in ("paper", "rbm_t"):
        bands = dict(chiabs_v=pred["connected_visible_ratio"]["band"], chiabs_h=pred["connected_hidden_ratio"]["band"], chi_v=pred["full_visible_ratio"]["band"], chi_h=pred["full_hidden_ratio"]["band"])
        gm_band = pred["geometric_mean_ratio"]["band"] if "geometric_mean_ratio" in pred else [0.8, 1.2]
    else:
        bands = dict(chiabs_v=pred["connected_visible_ratio"]["band"], chiabs_h=pred["connected_hidden_ratio"]["band"], chi_v=pred["full_visible_ratio"]["band"], chi_h=pred["full_hidden_ratio"]["band"])
        gm_band = pred["geometric_mean_ratio"]["band"]
    out = {}
    for q in Q:
        r = rr["ratios"][q]
        if r:
            out[q] = dict(band=bands.get(q), inside=bool(bands[q][0] <= r["ratio"] <= bands[q][1]) if bands.get(q) else None,
                          sigmas_from_own_size=((r["log_ratio"] - math.log(own[q])) / r["log_se"]) if r["log_se"] else None,
                          sigmas_from_n_based=((r["log_ratio"] - math.log(nb[q])) / r["log_se"]) if r["log_se"] else None)
    for form, g in rr["geometric_mean"].items():
        out[f"geometric_mean_{form}"] = dict(band=gm_band, inside=bool(gm_band[0] <= g["ratio"] <= gm_band[1]), sigmas_from_one=(math.log(g["ratio"]) / g["log_se"]) if g["log_se"] else None)
    return dict(verdicts=out, own_size_prediction=own, n_based_prediction=nb)


def cmd_analyze(a):
    rows, checks = gather()
    decl = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    P = decl.get("predictions", {})
    table = DN.table_of(rows)
    key = {"a": lambda arm: f"mnist14_{arm}_nh784", "b": lambda arm: f"mnist28_{arm}_nh196"}
    ratios = {}
    for arm in ARMS3:
        rr = ratios_of(table, key["a"](arm), key["b"](arm), arm)
        if rr:
            pred = P.get({"paper": "circuit", "rbm_t": "matched_rbm", "rbm_pcd": "plain_rbm"}[arm], {})
            rr.update(verdicts_of(rr, pred, arm) if pred else {}); ratios[arm] = rr
    # the sensitivity to the (784, 196) cadence: the ratios with this task's dense rows substituted for their seed's landed row
    sens = {}
    rows_s = []
    for r in rows:
        if r["dataset"] == "mnist28" and r["origin"] == "this_task" and r["tag"] == "ftd":
            r2 = dict(r); r2["source"] = "dense"; rows_s.append(r2)
        elif r["dataset"] == "mnist28" and r["origin"] != "this_task" and any(c["coarse_id"] == r["id"] for c in checks):
            r2 = dict(r); r2["source"] = "cadence_check"; rows_s.append(r2)
        else:
            rows_s.append(r)
    table_s = DN.table_of(rows_s)
    for arm in ("paper", "rbm_pcd"):
        rr = ratios_of(table_s, key["a"](arm), key["b"](arm), arm)
        if rr and arm in ratios:
            sens[arm] = {q: dict(with_landed=ratios[arm]["ratios"][q]["ratio"], with_dense_substituted=rr["ratios"][q]["ratio"], relative_change=rr["ratios"][q]["ratio"] / ratios[arm]["ratios"][q]["ratio"] - 1) for q in Q if rr["ratios"][q] and ratios[arm]["ratios"][q]}
            sens[arm]["geometric_mean"] = {form: dict(with_landed=ratios[arm]["geometric_mean"][form]["ratio"], with_dense_substituted=g["ratio"]) for form, g in rr["geometric_mean"].items() if form in ratios[arm]["geometric_mean"]}
            sens[arm]["n_substituted"] = table_s[key["b"](arm)]["n_dense"]
    # the matched RBM against the circuit
    matched = {}
    if "rbm_t" in ratios and "paper" in ratios:
        for q in Q:
            rt, rc = ratios["rbm_t"]["ratios"][q], ratios["paper"]["ratios"][q]
            if rt and rc:
                matched[f"ratio_{q}"] = dict(rbm_t=rt["ratio"], circuit=rc["ratio"], rbm_t_over_circuit=rt["ratio"] / rc["ratio"], within_10pct=bool(abs(math.log(rt["ratio"] / rc["ratio"])) <= math.log(1.1)))
        for k in ("mnist14_%s_nh784", "mnist28_%s_nh196"):
            et, ec = table.get(k % "rbm_t"), table.get(k % "paper")
            if et and ec:
                matched[f"peaks_{k % 'x'}"] = {q: dict(rbm_t=et[q]["gmean"], circuit=ec[q]["gmean"], rbm_t_over_circuit=et[q]["gmean"] / ec[q]["gmean"]) for q in Q if et[q] and ec[q]}
    # the connected constants per layer reading, per machine and member
    constants = {}
    for k, e in table.items():
        constants[k] = dict(arm=e["arm"], n_v=e["n_v"], nh=e["nh"], visible=e.get("chiabs_v_over_sqrt_layer"), hidden=e.get("chiabs_h_over_sqrt_layer"), full_visible=e.get("chi_v_over_sqrt_layer"), full_hidden=e.get("chi_h_over_sqrt_layer"))
    split = {}
    for k, e in table.items():
        x = e["nh"] / e["n_v"]
        split[k] = dict(arm=e["arm"], n_v=e["n_v"], nh=e["nh"], chih_over_chi=e["chih_over_chi_at_peak_mean"], sqrt_ratio=math.sqrt(x), mh_over_mv=e["mh_over_mv_at_peak_mean"], quarter_power=x ** -0.25,
                        slaving_lhs=e["slaving_lhs_mean"], slaving_rhs=e["slaving_rhs_mean"], slaving_ratio=(e["slaving_lhs_mean"] / e["slaving_rhs_mean"]) if e.get("slaving_rhs_mean") else None,
                        chiabsh_over_chiabs=e["chiabsh_over_chiabs_at_peak_mean"], first_modes=e["first_modes"], w_at_peak=e["w_v_mean"], tau=e["tau_v_mean"], step_at_peak=e["step_v_mean"])
    # the planted pair with the same estimator
    prow = planted_pair(); ptable = DN.table_of(prow); pratios = {}
    for arm in ARMS3:
        rr = ratios_of(ptable, f"planted500_{arm}_nh2000", f"planted2000_{arm}_nh500", arm)
        if rr:
            pratios[arm] = rr
    # the clauses
    clauses = {}
    cp = P.get("circuit", {}); cm = P.get("matched_rbm", {}); cr = P.get("plain_rbm", {})
    if "paper" in ratios:
        v = ratios["paper"]["verdicts"]; ec = table.get(key["a"]("paper"), {})
        cb = cp.get("connected_constant", {}).get("band", [0.25, 0.31])
        cons = [ec.get("chiabs_v_over_sqrt_layer"), ec.get("chiabs_h_over_sqrt_layer")]
        clauses["circuit"] = dict(connected_visible=v.get("chiabs_v"), connected_hidden=v.get("chiabs_h"), full_visible=v.get("chi_v"), full_hidden=v.get("chi_h"),
                                  constant_196_784=dict(values=cons, band=cb, inside=bool(all(c is not None and cb[0] <= c <= cb[1] for c in cons))),
                                  met=bool(v.get("chiabs_v", {}).get("inside") and v.get("chiabs_h", {}).get("inside")))
    if "rbm_t" in ratios:
        v = ratios["rbm_t"]["verdicts"]
        clauses["matched_rbm"] = dict(connected_visible=v.get("chiabs_v"), connected_hidden=v.get("chiabs_h"),
                                      within_10pct_of_circuit={q: matched.get(f"ratio_{q}", {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h")},
                                      peaks_196_784_within_10pct={q: bool(abs(math.log(x["rbm_t_over_circuit"])) <= math.log(1.1)) for q, x in matched.get("peaks_mnist14_x_nh784", {}).items()},
                                      met=bool(v.get("chiabs_v", {}).get("inside") and v.get("chiabs_h", {}).get("inside") and all(matched.get(f"ratio_{q}", {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h"))))
    if "rbm_pcd" in ratios:
        v = ratios["rbm_pcd"]["verdicts"]
        clauses["plain_rbm"] = dict(geometric_mean_full=v.get("geometric_mean_full"), geometric_mean_connected=v.get("geometric_mean_connected"), visible=v.get("chiabs_v"), hidden=v.get("chiabs_h"), full_visible=v.get("chi_v"), full_hidden=v.get("chi_h"),
                                    met=bool(v.get("geometric_mean_full", {}).get("inside") and v.get("geometric_mean_connected", {}).get("inside")))
    clauses["decision_met"] = bool(clauses.get("circuit", {}).get("met") and clauses.get("matched_rbm", {}).get("met") and clauses.get("plain_rbm", {}).get("met"))
    res = dict(table=table, ratios=ratios, sensitivity=sens, matched=matched, constants=constants, split=split, cadence_checks=checks, planted=dict(table=ptable, ratios=pratios), clauses=clauses,
               realizations=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], planted_realizations=[{k: v for k, v in r.items() if not k.startswith("_")} for r in prow],
               note="first-transition peaks along u1 (visible, N_v chi, paramagnet 1) and v1 (hidden, N_h chi^h), full and connected; Part Q's estimator; the swap ratios are (784, 196) OVER (196, 784) on real data and (2000, 500) over (500, 2000) on the planted pair; a seed's dense row is its realization and its coarse row the cadence check; this task's dense (784, 196) rows are cadence checks outside the means",
               written=utcnow())
    jdump(res, ROOT / "analysis.json")
    write_tables(res)


def f3(x, fmt="{:.3g}"):
    return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"


def _shape(e):
    return f"({e['n_v']}, {e['nh']})"


def write_tables(res):
    table, ratios, split, checks, matched, sens, pl = res["table"], res["ratios"], res["split"], res["cadence_checks"], res["matched"], res["sensitivity"], res["planted"]
    order = {"paper": 0, "rbm_t": 1, "rbm_pcd": 2}
    L = [f"# The true swapped real-data pair (196, 784) / (784, 196) on three machines (analysis.json; written {res['written']})", "",
         "## 1. Per machine and member (geometric mean over the resolved realizations; log sd in parentheses; sources: dense = chi at every update through the rise, landed_ft = the swap scout's cadence-5 rows, landed_pilot = its cadence-10 pilot)", "",
         "| machine | (N_v, N_h) | n | sources | visible peak N_v chi [realizations] | / sqrt(N_v) | hidden peak N_h chi^h | / sqrt(N_h) | connected visible | / sqrt(N_v) | connected hidden | / sqrt(N_h) | chi^h / chi at the peak | K = m_h / m_v | w_eff at peak | tau | step at peak | seconds per row |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(table.items(), key=lambda kv: (order[kv[1]["arm"]], -kv[1]["n_v"])):
        if not e["chi_v"]:
            L.append(f"| {ARM_NAME[e['arm']]} | {_shape(e)} | 0 | - | no resolved realization | - | - | - | - | - | - | - | - | - | - | - | - | - |"); continue
        vals = ", ".join(f"{v:.1f} ({x['source']}, s{x['seed']})" for v, x in zip(e["chi_v"]["values"], [x for x in e["realizations"] if not x["under_resolved"]]))
        L.append(f"| {ARM_NAME[e['arm']]} | {_shape(e)} | {e['n_resolved']} | {', '.join(e['sources'])} | {e['chi_v']['gmean']:.1f} ({f3(e['chi_v']['log_sd'], '{:.3f}')}) [{vals}] | {f3(e['chi_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chi_h'] and e['chi_h']['gmean'], '{:.1f}')} ({f3(e['chi_h'] and e['chi_h']['log_sd'], '{:.3f}')}) | {f3(e['chi_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chiabs_v'] and e['chiabs_v']['gmean'], '{:.2f}')} | {f3(e['chiabs_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chiabs_h'] and e['chiabs_h']['gmean'], '{:.2f}')} | {f3(e['chiabs_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chih_over_chi_at_peak_mean'], '{:.3f}')} | {f3(e['mh_over_mv_at_peak_mean'], '{:.3f}')} | {f3(e['w_v_mean'], '{:.3f}')} | {f3(e['tau_v_mean'], '{:.1f}')} | {f3(e['step_v_mean'], '{:.0f}')} | {f3(e['seconds_mean'], '{:.0f}')} |")
    L += ["", "## 2. The swap ratios, (784, 196) over (196, 784) (analysis.json ratios); own size: visible 2, hidden 1/2; the N-based laws (equal harmonic means 313.6): 1", "",
          "| machine | quantity | peak at (196, 784) | peak at (784, 196) | ratio | 16 to 84 | own size | N-based | declared band | inside | sigmas from own size | sigmas from N-based |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm in ARMS3:
        rr = ratios.get(arm)
        if not rr:
            continue
        for q in Q:
            r = rr["ratios"][q]; v = rr.get("verdicts", {}).get(q, {})
            if r:
                L.append(f"| {ARM_NAME[arm]} | {q} | {r['a']:.2f} | {r['b']:.2f} | {r['ratio']:.3f} | {r['ratio_16_84'][0]:.3f} to {r['ratio_16_84'][1]:.3f} | {rr['own_size_prediction'][q]:.1f} | {rr['n_based_prediction'][q]:.1f} | {v.get('band', '-')} | {v.get('inside', '-')} | {f3(v.get('sigmas_from_own_size'), '{:.1f}')} | {f3(v.get('sigmas_from_n_based'), '{:.1f}')} |")
        for form, g in rr["geometric_mean"].items():
            v = rr.get("verdicts", {}).get(f"geometric_mean_{form}", {})
            L.append(f"| {ARM_NAME[arm]} | geometric mean of the layers ({form}) | {g['a']:.2f} | {g['b']:.2f} | {g['ratio']:.3f} | {g['ratio_16_84'][0]:.3f} to {g['ratio_16_84'][1]:.3f} | 1.0 | 1.0 | {v.get('band', '-')} | {v.get('inside', '-')} | {f3(v.get('sigmas_from_one'), '{:.1f}')} (from 1) | - |")
    if pl.get("ratios"):
        L += ["", "## 3. Part Q's and Part T's planted pair, (2000, 500) over (500, 2000), read with this task's estimator from the landed metrics (analysis.json planted)", "",
              "| machine | quantity | peak at (500, 2000) | peak at (2000, 500) | ratio | 16 to 84 | n |", "|---|---|---|---|---|---|---|"]
        for arm in ARMS3:
            rr = pl["ratios"].get(arm)
            if not rr:
                continue
            for q in Q:
                r = rr["ratios"][q]
                if r:
                    L.append(f"| {ARM_NAME[arm]} | {q} | {r['a']:.2f} | {r['b']:.2f} | {r['ratio']:.3f} | {r['ratio_16_84'][0]:.3f} to {r['ratio_16_84'][1]:.3f} | {r['n_a']} / {r['n_b']} |")
            for form, g in rr["geometric_mean"].items():
                L.append(f"| {ARM_NAME[arm]} | geometric mean of the layers ({form}) | {g['a']:.2f} | {g['b']:.2f} | {g['ratio']:.3f} | {g['ratio_16_84'][0]:.3f} to {g['ratio_16_84'][1]:.3f} | - |")
        L += ["", "| machine | (N_v, N_h) | n | connected visible / sqrt(N_v) | connected hidden / sqrt(N_h) | full visible / sqrt(N_v) | full hidden / sqrt(N_h) | chi^h / chi | K |", "|---|---|---|---|---|---|---|---|---|"]
        for k, e in sorted(pl["table"].items(), key=lambda kv: (order[kv[1]["arm"]], kv[1]["n_v"])):
            if e["chi_v"]:
                L.append(f"| {ARM_NAME[e['arm']]} | {_shape(e)} | {e['n_resolved']} | {f3(e['chiabs_v_over_sqrt_layer'], '{:.3f}')} | {f3(e['chiabs_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chi_v_over_sqrt_layer'], '{:.3f}')} | {f3(e['chi_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chih_over_chi_at_peak_mean'], '{:.3f}')} | {f3(e['mh_over_mv_at_peak_mean'], '{:.3f}')} |")
    if matched:
        L += ["", "## 4. The matched RBM against the circuit (analysis.json matched)", "", "| quantity | rbm_t | circuit | rbm_t over circuit | within 10 percent |", "|---|---|---|---|---|"]
        for q in Q:
            m = matched.get(f"ratio_{q}")
            if m:
                L.append(f"| swap ratio {q} | {m['rbm_t']:.3f} | {m['circuit']:.3f} | {m['rbm_t_over_circuit']:.3f} | {m['within_10pct']} |")
        for k, lab in (("peaks_mnist14_x_nh784", "(196, 784)"), ("peaks_mnist28_x_nh196", "(784, 196)")):
            for q, x in matched.get(k, {}).items():
                L.append(f"| peak {q} at {lab} | {x['rbm_t']:.2f} | {x['circuit']:.2f} | {x['rbm_t_over_circuit']:.3f} | {abs(math.log(x['rbm_t_over_circuit'])) <= math.log(1.1)} |")
    L += ["", "## 5. The layer split at the visible peak and the slaving identity (analysis.json split)", "",
          "| machine | (N_v, N_h) | chi^h / chi | sqrt(N_h / N_v) | K = m_h / m_v | (N_v / N_h)^(1/4) | slaving lhs | slaving rhs (N_h / N_v) K^2 | lhs over rhs | chiabsh / chiabs | first mode | w_eff | tau | step |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(split.items(), key=lambda kv: (order[kv[1]["arm"]], -kv[1]["n_v"])):
        L.append(f"| {ARM_NAME[s['arm']]} | ({s['n_v']}, {s['nh']}) | {f3(s['chih_over_chi'], '{:.3f}')} | {s['sqrt_ratio']:.3f} | {f3(s['mh_over_mv'], '{:.3f}')} | {s['quarter_power']:.3f} | {f3(s['slaving_lhs'], '{:.3f}')} | {f3(s['slaving_rhs'], '{:.3f}')} | {f3(s['slaving_ratio'], '{:.3f}')} | {f3(s['chiabsh_over_chiabs'], '{:.3f}')} | {s['first_modes']} | {f3(s['w_at_peak'], '{:.3f}')} | {f3(s['tau'], '{:.1f}')} | {f3(s['step_at_peak'], '{:.0f}')} |")
    if checks:
        L += ["", "## 6. Cadence checks (analysis.json cadence_checks): a coarse row against the dense row of the same seed (chi at every update through the rise); the (784, 196) checks are outside the means", "",
              "| machine | (N_v, N_h) | seed | coarse row (tag, origin) | coarse: full visible / full hidden / connected visible / connected hidden (points in rise) | dense: the same (points) | dense over coarse: full v / full h / connected v / connected h | step at peak coarse / dense | coarse under-resolved |", "|---|---|---|---|---|---|---|---|---|"]
        for c in sorted(checks, key=lambda c: (order[c["arm"]], -c["n_v"], c["seed"])):
            a5, dn = c["coarse"], c["dense"]
            L.append(f"| {ARM_NAME[c['arm']]} | ({c['n_v']}, {c['nh']}) | {c['seed']} | {c['coarse_tag']}, {c['coarse_origin']} | {a5['chi_peak']:.1f} / {f3(a5['chih_peak'], '{:.1f}')} / {a5['chiabs_peak']:.2f} / {f3(a5['chiabsh_peak'], '{:.2f}')} ({a5['n_points_in_rise']}) | {dn['chi_peak']:.1f} / {f3(dn['chih_peak'], '{:.1f}')} / {dn['chiabs_peak']:.2f} / {f3(dn['chiabsh_peak'], '{:.2f}')} ({dn['n_points_in_rise']}) | "
                     f"{c['dense_over_coarse']:.3f} / {f3(c['dense_over_coarse_hidden'], '{:.3f}')} / {c['dense_over_coarse_connected']:.3f} / {f3(c['dense_over_coarse_connected_hidden'], '{:.3f}')} | {a5['step_at_peak']} / {dn['step_at_peak']} | {c['coarse_under_resolved']} |")
    if sens:
        L += ["", "## 7. Sensitivity of the swap ratios to the (784, 196) cadence (analysis.json sensitivity): the dense (784, 196) rows substituted for their seed's landed cadence-5 row", "",
              "| machine | quantity | ratio with the landed rows | with the dense rows substituted | relative change |", "|---|---|---|---|---|"]
        for arm, s in sens.items():
            for q in Q:
                if q in s:
                    L.append(f"| {ARM_NAME[arm]} | {q} | {s[q]['with_landed']:.3f} | {s[q]['with_dense_substituted']:.3f} | {100 * s[q]['relative_change']:+.1f} percent |")
            for form, g in s.get("geometric_mean", {}).items():
                L.append(f"| {ARM_NAME[arm]} | geometric mean ({form}) | {g['with_landed']:.3f} | {g['with_dense_substituted']:.3f} | {100 * (g['with_dense_substituted'] / g['with_landed'] - 1):+.1f} percent |")
    cl = res.get("clauses", {})
    if cl:
        L += ["", "## 8. The declared clauses (analysis.json clauses)", ""]
        for part, c in cl.items():
            if isinstance(c, dict):
                L.append(f"- {part}: met {c.get('met')}; " + "; ".join(f"{k} inside {v.get('inside')} (band {v.get('band')})" for k, v in c.items() if isinstance(v, dict) and "inside" in v) +
                         ("; " + "; ".join(f"{k}: {v}" for k, v in c.items() if isinstance(v, dict) and "inside" not in v) if any(isinstance(v, dict) and "inside" not in v for v in c.values()) else ""))
            else:
                L.append(f"- {part}: {c}")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); table = res["table"]; pl = res["planted"]
    rows, _ = gather(); prow = planted_pair()
    colors = {"visible": "C0", "hidden": "C3"}
    # 1. the paper's panel candidate: the planted pair (top) above the real-data pair (bottom), one column per machine; each layer's connected
    #    peak against its OWN size; the own-size line with the constant; the plain RBM's harmonic mean (one line: equal on both members)
    for form, qv, qh, ylabel, c_real, c_planted in (("connected", "chiabs_v", "chiabs_h", "first-transition peak, connected within-well chi", 0.28, 0.245), ("full", "chi_v", "chi_h", "first-transition peak, full chi along u1 (paramagnet 1)", 1.0, 0.75)):
        fig, ax = plt.subplots(2, 3, figsize=(16, 9), squeeze=False)
        for i, (tab, title_row, cs, hm_x, pair_label) in enumerate(((pl["table"], "planted two-mode data (Part Q, Part T): the pair (500, 2000) / (2000, 500), harmonic mean 800 on both", c_planted, 800.0, ("(500, 2000)", "(2000, 500)")),
                                                                     (table, "binarized MNIST (this task): the pair (196, 784) / (784, 196), harmonic mean 313.6 on both", c_real, M.harmonic_mean(196, 784), ("(196, 784)", "(784, 196)")))):
            for j, arm in enumerate(ARMS3):
                x = ax[i, j]
                for key, e in sorted(tab.items(), key=lambda kv: kv[1]["n_v"]):
                    if e["arm"] != arm or not e.get(qv) or not e.get(qh):
                        continue
                    first = e["n_v"] == min(ee["n_v"] for ee in tab.values() if ee["arm"] == arm)
                    for r in e["realizations"]:
                        if r["under_resolved"]:
                            continue
                        x.plot(e["n_v"], r[qv], "o", color=colors["visible"], ms=4, alpha=0.45); x.plot(e["nh"], r[qh], "s", color=colors["hidden"], ms=4, alpha=0.45)
                    x.plot(e["n_v"], e[qv]["gmean"], "o", color=colors["visible"], ms=11, mfc="none", mew=2, label="visible layer, read against N_v (mean over seeds)" if first else None)
                    x.plot(e["nh"], e[qh]["gmean"], "s", color=colors["hidden"], ms=11, mfc="none", mew=2, label="hidden layer, read against N_h (mean over seeds)" if first else None)
                    x.annotate(_shape(e), (e["n_v"], e[qv]["gmean"]), textcoords="offset points", xytext=(-8, 10), fontsize=7, color=colors["visible"], ha="right")
                    x.annotate(_shape(e), (e["nh"], e[qh]["gmean"]), textcoords="offset points", xytext=(8, -12), fontsize=7, color=colors["hidden"])
                    if arm == "rbm_pcd" and e.get("geometric_mean_" + form):
                        x.plot(hm_x, e["geometric_mean_" + form], "D", color="C2", ms=8, mfc="none", mew=1.5, label="geometric mean of the two layers, at the harmonic mean" if first else None)
                Ns = np.array([100.0, 5000.0])
                x.plot(Ns, cs * np.sqrt(Ns), ":", color="k", lw=1, label=f"own-size law: {cs} sqrt(N_layer)")
                if arm == "rbm_pcd":
                    x.axvline(hm_x, color="C2", ls="--", lw=0.8); x.annotate(f"harmonic mean = {hm_x:.0f} (both members)", (hm_x, x.get_ylim()[0] if False else 2.2), rotation=90, fontsize=7, color="C2", va="bottom", ha="right")
                x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel("size of the layer the peak is read on"); x.set_ylabel(ylabel)
                x.set_title(f"{ARM_NAME[arm]}", fontsize=9); x.grid(alpha=0.3, which="both"); x.legend(fontsize=6.5, loc="upper left")
            ax[i, 0].text(-0.12, 1.08, title_row, transform=ax[i, 0].transAxes, fontsize=9, fontweight="bold")
        fig.suptitle(f"the swapped pair on planted data (top) and on real data (bottom), {form} peaks: the circuit and the matched RBM read each layer against its own size, the plain RBM's geometric mean sits at the common harmonic mean", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(ROOT / "figures" / f"pair_panel_{form}.png", dpi=130); plt.close(fig)
    # 2. the ratios against the laws, three machines, real (filled) beside planted (open)
    fig, ax = plt.subplots(1, 1, figsize=(12, 4.8))
    labels = []; k = 0; mc = {"paper": "C0", "rbm_t": "C1", "rbm_pcd": "C2"}
    qs = list(Q) + ["geometric_mean_full", "geometric_mean_connected"]
    own = dict(chi_v=2.0, chi_h=0.5, chiabs_v=2.0, chiabs_h=0.5, geometric_mean_full=1.0, geometric_mean_connected=1.0)
    for arm in ARMS3:
        rr = res["ratios"].get(arm); pr = pl["ratios"].get(arm)
        if not rr:
            continue
        for q in qs:
            r = rr["ratios"].get(q) if q in Q else rr["geometric_mean"].get(q.split("_")[-1])
            if not r:
                continue
            ax.errorbar(k - 0.12, r["ratio"], yerr=[[r["ratio"] - r["ratio_16_84"][0]], [r["ratio_16_84"][1] - r["ratio"]]], fmt="o", color=mc[arm], capsize=3, label=f"{ARM_NAME[arm]}, real data" if q == "chi_v" else None)
            if pr:
                p = pr["ratios"].get(q) if q in Q else pr["geometric_mean"].get(q.split("_")[-1])
                if p:
                    ax.errorbar(k + 0.12, p["ratio"], yerr=[[p["ratio"] - p["ratio_16_84"][0]], [p["ratio_16_84"][1] - p["ratio"]]], fmt="D", color=mc[arm], mfc="none", capsize=3, label=f"{ARM_NAME[arm]}, planted pair" if q == "chi_v" else None)
            if arm != "rbm_pcd":
                ax.plot(k, own[q], "_", color="k", ms=20, mew=2, label="own-size law (circuit, matched RBM)" if k == 0 else None)
            ax.plot(k, 1.0, "_", color="C3", ms=20, mew=1.5, label="equal harmonic means (every N-based law; the plain RBM's geometric mean)" if k == 0 else None)
            labels.append(f"{arm}\n{q.replace('geometric_mean_', 'gm ')}"); k += 1
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=7); ax.set_yscale("log"); ax.set_ylabel("peak ratio, (784, 196) over (196, 784) [planted: (2000, 500) over (500, 2000)]")
    ax.set_yticks([0.25, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=7, ncol=2)
    ax.set_title("the swap ratios of the true swapped pair: real data (filled, 16 to 84 band) beside the planted pair (open)", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "ratios.png", dpi=130); plt.close(fig)
    # 3. the rises against w_eff per machine and member, both layers, every realization
    fig, ax = plt.subplots(3, 2, figsize=(12, 11), squeeze=False)
    for i, arm in enumerate(ARMS3):
        for j, (ds, nh) in enumerate((("mnist14", 784), ("mnist28", 196))):
            x = ax[i, j]
            for r in rows:
                if r["arm"] != arm or r["dataset"] != ds or r["nh"] != nh or not r["peak_first"]:
                    continue
                c = r["_curve"]; fin = np.isfinite(c["chi_first"])
                ls = "-" if r["source"] == "dense" else ":"
                ln, = x.plot(c["w"][fin], c["chi"][fin], ls, marker="o" if r["source"] == "dense" else ".", ms=2, lw=0.9, label=f"seed {r['seed']} ({r['source']}): visible {r['peak_first']['chi_peak']:.1f}")
                if "chih" in c:
                    x.plot(c["w"][fin], c["chih"][fin], ls, marker="x", ms=2.5, lw=0.6, color=ln.get_color(), alpha=0.6, label=f"seed {r['seed']}: hidden {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            x.axvline(1.0, color="k", ls=":", lw=0.8); x.set_yscale("log"); x.set_xlim(0.7, 1.5)
            x.set_xlabel("effective coupling w_eff of the top mode"); x.set_ylabel("N_v chi (circles) and N_h chi^h (crosses)")
            x.set_title(f"{ARM_NAME[arm]}, ({N_V[ds]}, {nh}): the first transition's window (solid: dense rows; dotted: cadence 5 or 10)", fontsize=8); x.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "rises.png", dpi=130); plt.close(fig)
    # 4. the cadence checks: chi against the update, coarse and dense of the same seed, per (machine, member) with a check
    cc = [c for c in res["cadence_checks"]]
    if cc:
        keys = sorted({(c["arm"], c["dataset"], c["nh"], c["seed"]) for c in cc}, key=lambda t: (order_arm(t[0]), t[1], t[3]))
        fig, ax = plt.subplots(1, len(keys), figsize=(4.5 * len(keys), 4), squeeze=False)
        for j, (arm, ds, nh, seed) in enumerate(keys):
            x = ax[0, j]
            for r in rows:
                if r["arm"] != arm or r["dataset"] != ds or r["nh"] != nh or r["seed"] != seed or not r["peak_first"]:
                    continue
                c = r["_curve"]; dense = r["source"] == "dense" or (r["origin"] == "this_task" and r["tag"] == "ftd")
                x.plot(c["step"], c["chi"], "o-" if dense else "s:", ms=2.5 if dense else 4, lw=0.8, label=f"{r['tag']} ({r['origin']}): visible peak {r['peak_first']['chi_peak']:.1f} at step {r['peak_first']['step_at_peak']}")
                if "chih" in c:
                    x.plot(c["step"], c["chih"], "x-" if dense else "x:", ms=2.5, lw=0.6, alpha=0.6, label=f"{r['tag']}: hidden peak {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            pk = [r["peak_first"]["step_at_peak"] for r in rows if r["arm"] == arm and r["dataset"] == ds and r["nh"] == nh and r["seed"] == seed and r["peak_first"]]
            if pk:
                x.set_xlim(max(0, min(pk) - 250), max(pk) + 150)
            x.set_yscale("log"); x.set_xlabel("update"); x.set_ylabel("N_v chi (circles) and N_h chi^h (crosses)"); x.set_title(f"{arm} ({N_V[ds]}, {nh}), seed {seed}: dense against coarse", fontsize=9); x.legend(fontsize=5.5)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "cadence_checks.png", dpi=130); plt.close(fig)
    print("figures written")


def order_arm(arm):
    return {"paper": 0, "rbm_t": 1, "rbm_pcd": 2}[arm]


def live_rows():
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-fc", "[e]4_fss_mnist28_pair.py (pilot|run) "], capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return 0


def cmd_coord(a):
    d = dict(agent="clln_edges_fss_mnist28_pair_agent",
             task="clln-edges E4 (task clln-e4-fss-mnist28-pair): the true swapped real-data pair (196, 784) / (784, 196) on the circuit, the matched RBM and the plain RBM; CPU only, single-thread torch, one lane on logical core 14, no GPU process",
             proc_pattern="e4_fss_mnist28_pair.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else max(int(a.cpu), live_rows()), gpu_procs=0, gpu_note="none: CPU only by the brief", lanes="logical core 14"),
             granted_to_peer=dict(cpu_cores=31, gpu_procs=8, note="logical core 14 only; nothing on 9-11, 25-27, 17, 18, 0, 2-6, 12, 13, 22-24, 28, 29, 7, 8"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the real-data reading of the paper's planted swap pair; rows of minutes")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "declare", "schedule", "figures", "queue", "analyze"):
        sub.add_parser(name)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS3)); s.add_argument("--steps", type=int)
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
