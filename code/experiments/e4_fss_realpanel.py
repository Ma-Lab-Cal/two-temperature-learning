"""Task clln-e4-fss-realpanel: the real-data panel of the finite-size-scaling Letter completed on three fronts (RESEARCH_PLAN.md 13.1, the RKM
thread; the pair scout's follow-ups 1 to 3, `results/e4_fss_mnist28_pair/` and docs/E4_PHASE.md Part AS). Everything but the shapes, the
datasets, the row list and the reading is the pair scout's driver (experiments/e4_fss_mnist28_pair.py, on the dense, swap, off-diagonal,
Bachtis, collapse and disorder drivers) installed under this task's root.

Part 1, the Fashion-MNIST pair. Fashion-MNIST through the programme's loader (`data.load_images("fashion", pool)`), binarized exactly as the
collapse scout binarizes MNIST (the same pooling, the threshold 0.5 on pixels / 255 area-pooled, the class-balanced 600-per-class draw of the
training pool with numpy default_rng(4242)): the true swapped pair (196, 784) from the 14x14 pooling and (784, 196) from 28x28, the circuit,
the temperature-matched RBM and the plain RBM at the matched init, three dense realizations per machine and member at the 0.1x rate.
Part 2, seeds 3 and 4 of the circuit and the matched RBM at MNIST (196, 784), the pair scout's schedule keys, read with the pair scout's
estimator into its tables beside the landed seeds 0 to 2 (the matched RBM's full-peak residual on that member with five seeds).
Part 3, the ratio-16 real pair (49, 784) / (784, 49) on binarized MNIST (7x7 through the collapse scout's mnist7 set, 28x28 through the Bachtis
scout's mnist28 set) at the 0.1x rate, the circuit and the matched RBM, three dense realizations per member (pilots first).

What is new over the pair driver (everything else is imported):
  datasets   fashion14 and fashion28 added to the collapse driver's table (kind mnist with image "fashion"; `build_dataset` patched to take the
             image name), mnist7 and mnist28 at the new hidden sizes
  shapes     SHAPES: f14_h784, f28_h196 (Part 1), m14_h784 (Part 2, the pair scout's shape and schedule), m7_h784, m28_h49 (Part 3)
  reading    `analyze`: three pairs (fashion, mnist, ratio16) through the pair scout's ratio and verdict code, the landed MNIST rows gathered from
             the swap, dense and pair scouts' roots, this task's rows added (Part 2's seeds into the (196, 784) member), the matched RBM's
             full-peak residual with five seeds, the constants per sqrt(N_layer) with the mean mode's N IPR per member, the splits and the
             slaving identity, the cadence checks; `figures`: the paper's panel extended to the three real pairs under the planted one

Commands (results under results/e4_fss_realpanel/):
  setup | declare | amend | pilot --shape S --arm A | schedule | run --shape S --arm A --seed k --tag ftd | queue | analyze | figures | coord | status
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
from experiments import e4_fss_mnist28_pair as P  # noqa: E402

EXP = "e4_fss_realpanel"
ROOT = results_dir(EXP)
SRC_SWAP = results_dir("e4_fss_mnist28")                  # Part AM: the landed (784, 196) circuit and plain-RBM rows
SRC_DENSE = results_dir("e4_fss_mnist28_dense")           # Part AR: the landed (784, 196) matched-RBM rows
SRC_PAIR = results_dir("e4_fss_mnist28_pair")             # Part AS: the landed (196, 784) rows of the three machines (seeds 0 to 2)
COORD = Path("coord/clln_edges_fss_realpanel_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

NEW_DATASETS = {"fashion14": dict(kind="mnist", image="fashion", pool=2, n_v=196), "fashion28": dict(kind="mnist", image="fashion", pool=1, n_v=784)}
SHAPES = {"f14_h784": ("fashion14", 784), "f28_h196": ("fashion28", 196),       # Part 1
          "m14_h784": ("mnist14", 784),                                           # Part 2 (the pair scout's shape)
          "m7_h784": ("mnist7", 784), "m28_h49": ("mnist28", 49)}                 # Part 3
SIZES = {"fashion14": [784], "fashion28": [196], "mnist14": [784], "mnist7": [784], "mnist28": [49]}
N_V = {"fashion14": 196, "fashion28": 784, "mnist14": 196, "mnist7": 49, "mnist28": 784}
PAIRS = {"fashion": ("f14_h784", "f28_h196"), "mnist": ("m14_h784", "m28_h196"), "ratio16": ("m7_h784", "m28_h49")}   # (a, b): the ratio is b over a
MEMBERS = dict(SHAPES, m28_h196=("mnist28", 196))        # the landed (784, 196) member of the MNIST pair (never run here)
PAIR_ARMS = {"fashion": ("paper", "rbm_t", "rbm_pcd"), "mnist": ("paper", "rbm_t", "rbm_pcd"), "ratio16": ("paper", "rbm_t")}
ARMS3 = P.ARMS3
ARM_NAME = DN.ARM_NAME
# the pilots: seed 0, chi every 5 over a window wide enough for either machine's timing. The MNIST (196, 784) and (784, 196) rows at this rate
# depart at 350 to 370 and peak at 520 to 580 (the circuit and the matched RBM), 190 to 305 / 295 to 535 (the plain RBM); Fashion's mean
# mode is weaker (its norm 0.59 sqrt(N_v) against MNIST's 0.81), so its onset may come later: 2500 updates with chi every 5 to 2000; the
# ratio-16 shapes have N 196 and cheap checkpoints: 2000 updates with chi every 5 to 1600 (Part AF's (49, 784) rows at 10x this rate
# peaked at 78 to 84). SVD every 10. The first two Fashion circuit pilots sat at w_eff 0.74 / 0.70 at update 1000 (the slow mean mode), so
# the later Fashion pilots take 4000 updates (the circuit's two at 2500 extend themselves when their window does not close).
PILOT_STEPS = {("f14_h784", "paper"): 2500, ("f14_h784", "rbm_t"): 4000, ("f14_h784", "rbm_pcd"): 2500,
               ("f28_h196", "paper"): 2500, ("f28_h196", "rbm_t"): 4000, ("f28_h196", "rbm_pcd"): 2500,
               ("m7_h784", "paper"): 2000, ("m7_h784", "rbm_t"): 2000, ("m28_h49", "paper"): 2000, ("m28_h49", "rbm_t"): 2000}
PILOT_SCHEDULE = {k: ([(2000, 5), (2500, 10)] if v == 2500 else [(3500, 5), (4000, 10)] if v == 4000 else [(1600, 5), (2000, 10)]) for k, v in PILOT_STEPS.items()}
PILOT_WAIT_S = 4 * 3600
_ORIG = {}


def install():
    """The pair scout's machinery (which installs the dense, swap, off-diagonal, Bachtis, collapse and disorder drivers' and the matched-RBM
    arm) with every root moved to this task's, the shape tables replaced and the Fashion sets added to the collapse driver's dataset table
    (its `build_dataset` patched to take the image name; never at import: the test modules share one process)."""
    if _ORIG:
        return
    P.install()
    _ORIG.update(M_ROOT=M.ROOT, O_ROOT=O.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT, D_ROOT=D.ROOT, DN_ROOT=DN.ROOT, C_COORD=C.COORD, O_COORD=O.COORD, M_COORD=M.COORD, DN_COORD=DN.COORD,
                 SHAPES=O.SHAPES, SIZES=O.SIZES, PILOT_STEPS=O.PILOT_STEPS, PILOT_SCHEDULE=O.PILOT_SCHEDULE, build_dataset=C.build_dataset, DATASETS=dict(C.DATASETS))
    M.ROOT = O.ROOT = B.ROOT = C.ROOT = D.ROOT = DN.ROOT = ROOT
    C.COORD = O.COORD = M.COORD = DN.COORD = COORD
    O.SHAPES = SHAPES; O.SIZES = SIZES; O.PILOT_STEPS = PILOT_STEPS; O.PILOT_SCHEDULE = PILOT_SCHEDULE
    C.DATASETS.update(NEW_DATASETS); C.build_dataset = build_dataset


def restore():
    if not _ORIG:
        return
    M.ROOT = _ORIG["M_ROOT"]; O.ROOT = _ORIG["O_ROOT"]; B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; D.ROOT = _ORIG["D_ROOT"]; DN.ROOT = _ORIG["DN_ROOT"]
    C.COORD = _ORIG["C_COORD"]; O.COORD = _ORIG["O_COORD"]; M.COORD = _ORIG["M_COORD"]; DN.COORD = _ORIG["DN_COORD"]
    O.SHAPES = _ORIG["SHAPES"]; O.SIZES = _ORIG["SIZES"]; O.PILOT_STEPS = _ORIG["PILOT_STEPS"]; O.PILOT_SCHEDULE = _ORIG["PILOT_SCHEDULE"]
    C.build_dataset = _ORIG["build_dataset"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()
    P.restore()


def build_dataset(name):
    """The collapse scout's binarization on any image dataset of the programme's loader: pixels / 255 area-pooled, threshold 0.5 to +-1, the
    class-balanced 600-per-class draw of the dataset's own training pool with numpy default_rng(4242). On "mnist" it is the collapse scout's
    function line for line (the mnist7, mnist14 and mnist28 sets rebuild bit for bit)."""
    spec = C.DATASETS[name]
    if spec["kind"] != "mnist":
        return _ORIG["build_dataset"](name)
    from clln_edges import data as cd
    d = cd.load_images(spec.get("image", "mnist"), pool=spec["pool"])
    x, y = d[0], d[1]; pool_idx = d.train_pool
    rng = np.random.default_rng(C.DATA_SEED)
    idx = np.sort(np.concatenate([rng.choice(pool_idx[y[pool_idx] == c], C.PER_CLASS, replace=False) for c in range(10)]))
    s = np.where(x[idx] > C.MNIST_THRESHOLD, 1.0, -1.0).astype(np.float64)
    return dict(spins=s, indices=idx, labels=y[idx])


def shape_of(name):
    return SHAPES[name]


def make_run(shape, arm, seed, steps=None, tag="", every=None, setting=None):
    """A circuit or plain-RBM row through the Bachtis Run, a matched-RBM row through the disorder scout's Run (the pair scout's path, the
    plain RBM at the matched init on every dataset)."""
    ds, nh = shape_of(shape)
    S = setting or P.run_setting(ds, nh, arm, tag=tag)
    if arm == "rbm_t":
        return D.Run(ds, arm, nh, seed, "cpu", S, D.get_rates(), steps=steps, tag=tag, every=every)
    return B.Run(ds, arm, nh, seed, "cpu", S, B.get_rates(), steps=steps, tag=tag, every=every)


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def cmd_setup(a):
    """The rates (the pair scout's numbers on every dataset here), the schedule file (the pair scout's keys, so Part 2's rows take the landed
    (196, 784) schedules) and the data (the five sets built under this root by the collapse scout's rule; the MNIST sets checked against the
    landed data reports, the Fashion sets reported beside them)."""
    for sub in ("pilots", "data", "logs", "claims"):
        (ROOT / sub).mkdir(parents=True, exist_ok=True)
    r = jload(SRC_PAIR / "rates.json")
    for name in C.DATASETS:
        r.setdefault(name, dict(r["mnist28"]))
    r["_rule"] = "the pair scout's rates (0.1 x the collapse scout's sized rates: 1.275e-6 on the circuit and the matched RBM, 1.594e-5 on the plain RBM) on every dataset here, Fashion included (the collapse scout's sized rate is one number on every image set)"
    jdump(r, ROOT / "rates.json")
    sch = jload(SRC_PAIR / "pilots" / "schedule.json"); sp = O.schedule_path()
    cur = jload(sp) if sp.exists() else {}
    cur.update({k: v for k, v in sch.items() if k not in cur}); jdump(cur, sp)
    rep = {name: P.data_row(name) for name in ("mnist7", "mnist14", "mnist28", "fashion14", "fashion28")}
    for name, src in (("mnist7", results_dir("e4_rkm_collapse") / "data" / "data_report.json"), ("mnist14", SRC_PAIR / "data" / "data_report.json"), ("mnist28", SRC_PAIR / "data" / "data_report.json")):
        if src.exists():
            bd = jload(src).get(name, {}); row = rep[name]
            rep[f"_check_{name}"] = dict(source=str(src), landed_top3=bd.get("cov_eig_top8", [])[:3], here_top3=row["cov_eig_top8"][:3], landed_frac_on=bd.get("frac_on"), here_frac_on=row["frac_on"],
                                        equal=bool(np.allclose(bd.get("cov_eig_top8", [])[:3], row["cov_eig_top8"][:3], rtol=1e-9)) if bd else None)
    for name in ("fashion14", "fashion28", "mnist7", "mnist14", "mnist28"):
        rep[name]["dark_fraction"] = 1.0 - rep[name]["frac_on"]
    jdump(rep, ROOT / "data" / "data_report.json")
    print("setup done", ROOT, "datasets", sorted(C.DATASETS), "arms", sorted(C.ARMS))
    print(json.dumps({k: v for k, v in rep.items() if k.startswith("_check")}, indent=1))
    for name in ("mnist7", "mnist14", "mnist28", "fashion14", "fashion28"):
        print(name, json.dumps({k: rep[name][k] for k in ("n_v", "frac_on", "dark_fraction", "mean_mode_n_ipr", "mean_norm_over_sqrt_nv", "chi_data_nv")}))


def dense_schedule(pf, dep, pilot_steps):
    """The dense scout's schedule from a pilot with one guard: the dense window opens at the EARLIEST of the mean's departure, the first
    departed mode's step and half the peak (on a set whose first transition is not the mean mode's the mean may depart after the window)."""
    deps = [x for x in (dep or []) if x]
    t0 = min(deps + [int(pf["step_at_peak"]) // 2]) if deps else int(pf["step_at_peak"]) // 2
    d2 = [t0] + list(dep[1:]) if dep else [t0]
    return DN.dense_schedule_from_pilot(pf, d2, pilot_steps)


def pilot_path(ds, arm, nh, tag=""):
    return ROOT / "pilots" / f"{ds}_{arm}_nh{nh}{('_' + tag) if tag else ''}.json"


def cmd_pilot(a):
    """A pilot at seed 0 with the wide cadence-5 window; when the first transition's window does not close inside the budget (no
    `peak_first`, as a slow mean mode may give) the pilot is EXTENDED: a fresh row at twice the updates with the cadence-5 window moved out
    in step (ids `_pilotx`, `_pilotxx`), the record written under the same pilot name with `extended` set; a dense row waits for a record
    that carries a peak."""
    ds, nh = shape_of(a.shape)
    steps = a.steps or PILOT_STEPS[(a.shape, a.arm)]
    sched = [tuple(int(x) for x in part.split(":")) for part in a.schedule.split(",")] if a.schedule else PILOT_SCHEDULE[(a.shape, a.arm)]
    pfile = pilot_path(ds, arm := a.arm, nh, a.tag)
    prev = jload(pfile) if pfile.exists() else None
    ext = ""
    if prev and prev.get("peak_first") and not a.fresh:
        print("exists", pfile); return
    if prev and not prev.get("peak_first") and not a.fresh:
        ext = "x" * (len(prev.get("extended", "")) + 1); steps = int(prev["steps"] * 2)
        sched = [(int(u * 2), e) for u, e in prev["chi_schedule"]]
    for attempt in range(3):
        S = P.run_setting(ds, nh, arm); S["chi_schedule"] = [(min(u, steps), e) for u, e in sched]; S["chi_every"] = 10
        r = make_run(a.shape, arm, a.seed, steps=steps, tag="pilot" + ext + a.tag, every=10, setting=S)
        if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
            print("exists", r.id)
            M_, cfg = C.load_run(r.dir)
            r.metrics = [{k: float(M_[k][i]) for k in M_} for i in range(len(M_["step"]))]
        else:
            r.train()
        rec = dict(shape=a.shape, dataset=ds, arm=arm, nh=nh, n_v=r.n_v, N=r.N, seed=a.seed, steps=steps, rate=r.rate, chi_schedule=S["chi_schedule"], rbm_sigma0=S["rbm_sigma0"], run_id=r.id, extended=ext, **O.pilot_record(r, steps))
        if rec["peak_first"]:
            rec["implied_ftd"] = dense_schedule(rec["peak_first"], rec["departures"], steps)
            dep = rec["departures"][0]; rec["rise_span_updates"] = (rec["peak_first"]["step_at_peak"] - dep) if dep else None
        jdump(rec, pfile); print(json.dumps(rec, default=str))
        if rec["peak_first"] or attempt == 2:
            break
        ext += "x"; steps *= 2; sched = [(int(u * 2), e) for u, e in sched]
        print("no first-transition window inside", steps // 2, "updates: extending the pilot to", steps)


def cmd_schedule(a):
    """The dense schedules of this task's shapes from their pilots (keys `<dataset>_<arm>_nh<nh>_ftd`); idempotent, never overwrites."""
    sp = O.schedule_path(); out = jload(sp) if sp.exists() else {}
    for p in sorted((ROOT / "pilots").glob("*_nh*.json")):
        r = jload(p)
        if not r.get("peak_first") or "_" in p.stem.split("_nh")[1]:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ftd"
        if key in out:
            continue
        sch = dense_schedule(r["peak_first"], r["departures"], r["steps"]); sch["pilot"] = p.name
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, sp)


def cmd_run(a):
    """A row; a dense row whose schedule key is missing waits for its shape's pilot record (the other lane may be running it; Part AR's
    mechanic iii) and writes the schedule from it."""
    ds, nh = shape_of(a.shape)
    key = f"{ds}_{a.arm}_nh{nh}" + (f"_{a.tag}" if a.tag else "")
    pilot = ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}.json"

    def have():
        return O.schedule_path().exists() and key in jload(O.schedule_path())
    t0 = time.time()
    while a.tag and not have():
        if pilot.exists() and jload(pilot).get("peak_first"):
            cmd_schedule(a)
            if have():
                break
        if time.time() - t0 > PILOT_WAIT_S:
            print("no schedule for", key); sys.exit(3)
        time.sleep(30)
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """The two lanes' lines (one file, claimed by line index): the ten pilots first (Fashion, then the ratio-16 shapes), Part 2's four rows
    (no pilot needed), then the dense rows at seeds 1 and 2 per machine and member (Fashion, then ratio 16), then every seed 0."""
    rows = []
    for arm in ARMS3:
        rows += [f"pilot --shape f14_h784 --arm {arm}", f"pilot --shape f28_h196 --arm {arm}"]
    for arm in ("paper", "rbm_t"):
        rows += [f"pilot --shape m7_h784 --arm {arm}", f"pilot --shape m28_h49 --arm {arm}"]
    for arm in ("paper", "rbm_t"):
        rows += [f"run --shape m14_h784 --arm {arm} --seed 3 --tag ftd", f"run --shape m14_h784 --arm {arm} --seed 4 --tag ftd"]
    for arm in ARMS3:
        for shape in ("f14_h784", "f28_h196"):
            rows += [f"run --shape {shape} --arm {arm} --seed 1 --tag ftd", f"run --shape {shape} --arm {arm} --seed 2 --tag ftd"]
    for arm in ("paper", "rbm_t"):
        for shape in ("m7_h784", "m28_h49"):
            rows += [f"run --shape {shape} --arm {arm} --seed 1 --tag ftd", f"run --shape {shape} --arm {arm} --seed 2 --tag ftd"]
    for arm in ARMS3:
        for shape in ("f14_h784", "f28_h196"):
            rows.append(f"run --shape {shape} --arm {arm} --seed 0 --tag ftd")
    for arm in ("paper", "rbm_t"):
        for shape in ("m7_h784", "m28_h49"):
            rows.append(f"run --shape {shape} --arm {arm} --seed 0 --tag ftd")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
IPR_EXPONENT = -0.42                                       # Part AK: the connected within-well peak falls as the pattern's I4 to the -0.42 (se 0.004) at beta 0.1


def cmd_declare(a):
    rep = jload(ROOT / "data" / "data_report.json")
    pair = jload(SRC_PAIR / "analysis.json"); pt = pair["table"]; pr = pair["ratios"]; pdecl = jload(SRC_PAIR / "declared.json")["predictions"]
    c_mnist = 0.29                                          # Part AS: the connected constant per sqrt(N_layer) on both members of the MNIST pair (0.290 / 0.291 and 0.291 / 0.274)
    ipr_m = 0.5 * (rep["mnist14"]["mean_mode_n_ipr"] + rep["mnist28"]["mean_mode_n_ipr"])
    c_f = {n: c_mnist * (rep[n]["mean_mode_n_ipr"] / ipr_m) ** IPR_EXPONENT for n in ("fashion14", "fashion28")}
    c_f_mean = 0.5 * (c_f["fashion14"] + c_f["fashion28"])
    pm = {arm: {q: pr[arm]["ratios"][q]["ratio"] for q in DN.Q} for arm in ARMS3}
    gm = {arm: {f: pr[arm]["geometric_mean"][f]["ratio"] for f in ("full", "connected")} for arm in ARMS3}
    # the full peak's other-layer exponent read from the MNIST pair: (784, 196) over (196, 784) = 2 x 4^(-b) on the visible layer
    b_full = -math.log(pm["paper"]["chi_v"] / 2.0) / math.log(4.0)
    r16 = {"b_partq": 0.10, "b_mnist_pair": b_full}
    full16 = {k: dict(visible=4.0 * 16 ** (-b), hidden=0.25 * 16 ** b) for k, b in r16.items()}
    mt = pair["matched"]["peaks_mnist14_x_nh784"]
    d = dict(
        declared_at=utcnow(), task="clln-e4-fss-realpanel",
        base="the pair scout's declaration results/e4_fss_mnist28_pair/declared.json (and through it the dense, swap and disorder scouts') for every clause not restated here: the machines, the published one-sided contrastive local rule on every parameter, the rates (results/e4_fss_realpanel/rates.json, the pair scout's numbers on every dataset), Part Q's first-transition estimator (first_window / peak_first along u1; 128 chains x 300 sweeps; the under-resolved rule), the dense cadence from a pilot per (shape, arm), the plain RBM at the matched init on every member (rbm_sigma0_fixed_for cleared)",
        question="three completions of the Letter's real-data panel: (1) does the true swapped pair read the own-size law on a SECOND real dataset, Fashion-MNIST, with the connected constant moved by the mean mode's participation ratio as Part AK's law says, and does the plain RBM's full geometric-mean deviation keep its sign; (2) is the matched RBM's full-peak residual at MNIST (196, 784) Part T's 5 to 9 percent or a one-seed fluctuation, at five seeds; (3) at ratio 16 on real data does the connected observable keep the own-size law (4 and 1/4 across the swap) while the full peak's second-order shortfall grows with the ratio",
        data={n: dict(n_v=rep[n]["n_v"], frac_on=rep[n]["frac_on"], dark_fraction=rep[n]["dark_fraction"], mean_mode_n_ipr=rep[n]["mean_mode_n_ipr"], mean_norm_over_sqrt_nv=rep[n]["mean_norm_over_sqrt_nv"], chi_data_nv_top=rep[n]["chi_data_nv"][:3])
              for n in ("fashion14", "fashion28", "mnist7", "mnist14", "mnist28")},
        data_note="Fashion-MNIST (the Zalando idx files under the datasets root, the second-dataset task's landed loader) binarized by the collapse scout's rule (pixels / 255 area-pooled, threshold 0.5 to +-1, 600 per class of the training pool with numpy default_rng(4242)): 30 to 32 percent of the pixels on (dark fraction 0.68 to 0.70) against MNIST's 11 to 13 percent (dark 0.87 to 0.89); the mean mode's N IPR 2.09 / 2.16 against MNIST's 1.30 to 1.36 and its norm 0.59 sqrt(N_v) against 0.81; the MNIST sets rebuilt under this root equal the landed ones (data_report.json _check_* keys)",
        shapes={k: dict(dataset=v[0], n_v=N_V[v[0]], nh=v[1], N=math.sqrt(N_V[v[0]] * v[1]), harmonic_mean=M.harmonic_mean(N_V[v[0]], v[1])) for k, v in SHAPES.items()},
        rows=dict(
            part1="(196, 784) from the 14x14 pooling and (784, 196) from 28x28 on Fashion: the circuit, the matched RBM (rbm_t) and the plain RBM (rbm_pcd); a pilot per (shape, arm) at seed 0 (2500 updates with chi every 5 to 2000, 1500 / 1200 on the plain RBM), the dense schedule from the pilot (chi at every update from the earliest of the mean's departure, the first departed mode's step and half the peak to 50 past the window's end), dense rows at seeds 1, 2, then 0 (the pilot is seed 0's cadence check once its dense row lands)",
            part2="MNIST (196, 784) at seeds 3 and 4 on the circuit and the matched RBM with the pair scout's schedule keys (mnist14_<arm>_nh784_ftd, copied at setup), read into the pair scout's tables beside its seeds 0 to 2 (the five-seed member); the landed (784, 196) member unchanged",
            part3="(49, 784) from the 7x7 pooling and (784, 49) from 28x28 on MNIST at the 0.1x rate: the circuit and the matched RBM; pilots per (shape, arm) at seed 0 (2000 updates with chi every 5 to 1600), dense rows at seeds 1, 2, then 0; Part AF's (49, 784) circuit rows (at 10x this rate) are NOT reused",
            estimator="the pair scout's (DN.table_of / P.ratios_of / P.verdicts_of): the first-transition window along u1, inside it the peaks of N_v chi (full visible), chiabs (connected visible), N_h chi^h (full hidden) and chiabsh (connected hidden); the split and K at the visible peak; geometric means over the resolved realizations with the log standard error; every swap ratio is the LARGER-N_v member over the smaller: (784, 196) over (196, 784) on Fashion and MNIST, (784, 49) over (49, 784) at ratio 16"),
        read_before_the_rows=dict(
            mnist_pair=dict(source="results/e4_fss_mnist28_pair/analysis.json (Part AS)", connected_ratios={arm: dict(chiabs_v=pm[arm]["chiabs_v"], chiabs_h=pm[arm]["chiabs_h"]) for arm in ARMS3},
                            full_ratios={arm: dict(chi_v=pm[arm]["chi_v"], chi_h=pm[arm]["chi_h"]) for arm in ARMS3}, geometric_mean_ratios=gm,
                            constants_196_784={arm: dict(visible=pt[f"mnist14_{arm}_nh784"]["chiabs_v_over_sqrt_layer"], hidden=pt[f"mnist14_{arm}_nh784"]["chiabs_h_over_sqrt_layer"]) for arm in ARMS3},
                            constants_784_196={arm: dict(visible=pt[f"mnist28_{arm}_nh196"]["chiabs_v_over_sqrt_layer"], hidden=pt[f"mnist28_{arm}_nh196"]["chiabs_h_over_sqrt_layer"]) for arm in ARMS3},
                            matched_over_circuit_peaks_196_784={q: mt[q]["rbm_t_over_circuit"] for q in DN.Q},
                            full_other_layer_exponent_b=b_full, note="the full visible ratio 2 x 4^(-b) on the MNIST pair gives b = {:.3f} (Part Q's planted 0.10, the dense scout's 0.08)".format(b_full)),
            part_ak=dict(law="the connected within-well peak falls as the pattern's I4 (N IPR) to the -0.42 (se 0.004) at beta 0.1 (Part AK, planted matrices at (500, 2000), (2000, 500), (1000, 1000)); the training-protocol constant is the static law at the learned mode's I4 times a bias factor",
                         mnist_constant=c_mnist, mnist_n_ipr=ipr_m, fashion_n_ipr={n: rep[n]["mean_mode_n_ipr"] for n in ("fashion14", "fashion28")}, predicted_fashion_constant=c_f),
            part_t=dict(residual="the matched RBM's peaks 5 to 9 percent above the circuit's on the planted off-diagonal shapes (Part T); at MNIST (196, 784) with three seeds its full peaks read 1.072 / 1.082 of the circuit's, its connected peaks 1.002 / 1.007 (Part AS); at (784, 196) 0.968 / 0.965 full"),
            part_ai=dict(note="the own-size law at N_layer 125 carries a 13 to 16 percent finite-size deficit on planted data (Part AI); a 49-spin layer may carry more, so the ratio-16 bands on the connected observable are 20 percent wide")),
        predictions=dict(
            fashion=dict(
                circuit=dict(
                    law="each layer's connected peak follows its OWN size (the N-based laws say 1 on this pair, equal harmonic means 313.6)",
                    connected_visible_ratio=dict(value=2.0, band=[1.7, 2.3]), connected_hidden_ratio=dict(value=0.5, band=[0.435, 0.575]),
                    full_visible_ratio=dict(value=2.0 * 4 ** (-b_full), band=[1.4, 2.0], note="own size 2 times the other-layer factor 4^(-b) with b from the MNIST pair ({:.3f}): {:.2f}; MNIST read 1.62".format(b_full, 2.0 * 4 ** (-b_full))),
                    full_hidden_ratio=dict(value=0.25 * 4 ** b_full * 2, band=[0.3, 0.5], note="the inverse factor on 1/2: {:.2f}; MNIST read 0.38".format(0.5 * 4 ** b_full)),
                    geometric_mean_ratio=dict(full=0.8, connected=1.0, band=[0.8, 1.2], note="sqrt(2 x 1/2) = 1 on the connected observable; the full one carries the other-layer factor squared under the root: MNIST read 0.78"),
                    connected_constant=dict(value=c_f_mean, band=[round(0.85 * c_f_mean, 3), round(1.15 * c_f_mean, 3)], per_member=c_f,
                                            note="Part AK's law applied from the MNIST constant {:.2f} at N IPR {:.2f} to Fashion's N IPR {:.2f} / {:.2f}: {:.3f} / {:.3f}, both layers of both members within 15 percent; the null 'the constant is a number of the machine, not of the data' predicts {:.2f} (outside the band by construction)".format(c_mnist, ipr_m, rep["fashion14"]["mean_mode_n_ipr"], rep["fashion28"]["mean_mode_n_ipr"], c_f["fashion14"], c_f["fashion28"], c_mnist)),
                    split=dict(chih_over_chi_196_784=2.0, chih_over_chi_784_196=0.5, band_rel=0.2, mh_over_mv_196_784=4 ** -0.25, mh_over_mv_784_196=4 ** 0.25, slaving_within=0.05, rule="sqrt(N_h / N_v), (N_v / N_h)^(1/4); chi_h / chi_v = (N_h / N_v) K^2"),
                    position=dict(w_eff_at_peak=[1.08, 1.22], tau_peak=[15, 30], first_mode=0, note="the mean mode first on both members (alternative D: read on the mode it follows); the timing is set by the pilots (the weaker mean mode, 0.59 against 0.81, may depart later than MNIST's 350 to 370 updates)")),
                matched_rbm=dict(
                    law="the circuit's (Part T, Part AR, Part AS)", connected_visible_ratio=dict(value=2.0, band=[1.7, 2.3]), connected_hidden_ratio=dict(value=0.5, band=[0.435, 0.575]),
                    full_visible_ratio=dict(value=2.0 * 4 ** (-b_full), band=[1.3, 2.0]), full_hidden_ratio=dict(value=0.5 * 4 ** b_full, band=[0.28, 0.5]),
                    connected_constant=dict(value=c_f_mean, band=[round(0.85 * c_f_mean, 3), round(1.15 * c_f_mean, 3)]),
                    agreement_with_circuit=dict(connected_ratios_within=0.10, connected_peaks_within=0.10, full_peaks="0.95 to 1.10 of the circuit's (Part T's residual on the member with the larger hidden layer)"),
                    split=dict(chih_over_chi_196_784=2.0, band_rel=0.2, mh_over_mv_196_784=4 ** -0.25), position=dict(w_eff_at_peak=[1.08, 1.22], first_mode=0)),
                plain_rbm=dict(
                    law="both layers follow the harmonic mean (313.6 on both members): the geometric means over the layers equal across the swap; the layers split by the local susceptibilities",
                    geometric_mean_ratio=dict(full=0.9, connected=1.0, band=[0.87, 1.15], note="the connected geometric mean 1 within 15 percent; the full one read 0.906 on MNIST (below 1 by three standard errors): the SIGN TEST of this part is whether the full deviation stays below 1 on Fashion"),
                    full_geometric_mean_sign=dict(predicted="below 1", band_if_below=[0.85, 0.97], note="predicted to persist (the full peak's hopping term depends on the layer whose spins the chains flip, which the swap exchanges); a ratio at or above 1 marks the MNIST deviation as data-dependent or noise"),
                    split_196_784=dict(chih_over_chi=1.18, band_rel=0.2, chiabsh_over_chiabs=1.17), split_784_196=dict(chih_over_chi=0.82, band_rel=0.2),
                    full_visible_ratio=dict(value=pdecl["plain_rbm"]["full_visible_ratio"]["value"], band=[1.0, 1.5]), full_hidden_ratio=dict(value=pdecl["plain_rbm"]["full_hidden_ratio"]["value"], band=[0.6, 1.0]),
                    connected_visible_ratio=dict(value=pdecl["plain_rbm"]["connected_visible_ratio"]["value"], band=[1.05, 1.5]), connected_hidden_ratio=dict(value=pdecl["plain_rbm"]["connected_hidden_ratio"]["value"], band=[0.67, 0.95]),
                    position=dict(w_eff_at_peak=[1.1, 1.25], first_mode=0)),
                cadence_check=dict(dense_over_cadence5=dict(value=1.02, band=[0.98, 1.08], note="the pilot (cadence 5) against the dense seed-0 row: within 2 percent on the connected peaks, within 8 on the full ones (Part AS: 1 to 2 and 8 to 21 percent on a 215-update rise)"))),
            part2=dict(
                matched_full_residual=dict(value=1.07, band=[1.04, 1.10], note="the matched RBM's full peaks over the circuit's at (196, 784) with FIVE seeds each (geometric means, the log standard error propagated): Part T's residual (1.05 to 1.09) on this member, both layers; the alternative is a ratio within one standard error of 1 (a one-seed fluctuation) or above 1.10"),
                matched_connected_residual=dict(value=1.0, band=[0.97, 1.03]),
                circuit_constant_five_seeds=dict(value=0.29, band=[0.27, 0.31], note="the circuit's connected constant at (196, 784) over five seeds stays at Part AS's 0.290 / 0.291"),
                swap_ratios_five_seeds=dict(connected_visible=dict(value=2.0, band=[1.8, 2.2]), connected_hidden=dict(value=0.5, band=[0.45, 0.55]), note="Part AS's 2.012 / 0.471 re-read with the five-seed member"),
                new_seeds_within=dict(value=0.1, note="seeds 3 and 4 of each machine within 10 percent of the three-seed geometric mean on the connected peaks (the landed log sd 0.01 to 0.03)")),
            ratio16=dict(
                circuit=dict(
                    law="own size on the connected observable: the visible peak c sqrt(784) over c sqrt(49), 4; the hidden 1/4",
                    connected_visible_ratio=dict(value=4.0, band=[3.3, 4.9], note="20 percent wide for the 49-spin layer's finite-size deficit (Part AI: 13 to 16 percent at N_layer 125 on planted data, which would read 4.6 to 4.8 here); the N-based laws (equal harmonic means 95.0, equal sqrt(N_v N_h) 196) say 1"),
                    connected_hidden_ratio=dict(value=0.25, band=[0.204, 0.30]),
                    full_visible_ratio=dict(value=full16["b_mnist_pair"]["visible"], band=[2.3, 3.4], note="4 x 16^(-b): b 0.10 (Part Q) gives {:.2f}, b {:.3f} (the MNIST pair) {:.2f}; the own-size value 4 is the alternative (no second-order term); the shortfall factor against own size, {:.2f} to {:.2f}, GROWS from the ratio-4 pair's 0.81".format(full16["b_partq"]["visible"], b_full, full16["b_mnist_pair"]["visible"], full16["b_mnist_pair"]["visible"] / 4, full16["b_partq"]["visible"] / 4)),
                    full_hidden_ratio=dict(value=full16["b_mnist_pair"]["hidden"], band=[0.29, 0.43], note="0.25 x 16^b: {:.2f} to {:.2f}".format(full16["b_partq"]["hidden"], full16["b_mnist_pair"]["hidden"])),
                    connected_constant=dict(value=0.29, band_784=[0.25, 0.31], band_49=[0.22, 0.31], note="the MNIST constant on the 784-spin layer of each member; on the 49-spin layer the band allows a 20 percent finite-size deficit (Part AF's (49, 196) and (49, 784) rows at 10x the rate read 0.277 on both layers; the mean mode's N IPR 1.30 at 7x7 against 1.36 at 28x28, a 2 percent move of the constant under Part AK's law)"),
                    split=dict(chih_over_chi_49_784=4.0, chih_over_chi_784_49=0.25, band_rel=0.25, mh_over_mv_49_784=16 ** -0.25, mh_over_mv_784_49=16 ** 0.25, slaving_within=0.05),
                    position=dict(w_eff_at_peak=[1.08, 1.25], first_mode=0, timing="Part AF's (49, 784) rows at 10x the rate peaked at 78 to 84 updates, so about 800 here; the (784, 49) member is set by its pilot")),
                matched_rbm=dict(law="the circuit's", connected_visible_ratio=dict(value=4.0, band=[3.3, 4.9]), connected_hidden_ratio=dict(value=0.25, band=[0.204, 0.30]),
                                 full_visible_ratio=dict(value=full16["b_mnist_pair"]["visible"], band=[2.1, 3.4]), full_hidden_ratio=dict(value=full16["b_mnist_pair"]["hidden"], band=[0.27, 0.45]),
                                 agreement_with_circuit=dict(connected_ratios_within=0.10, connected_peaks_within=0.10, full_peaks="0.95 to 1.10 of the circuit's on the member with the larger hidden layer, (49, 784)")),
                cadence_check=dict(dense_over_cadence5=dict(value=1.02, band=[0.98, 1.10])))),
        alternatives=[
            "(A) every law transfers: on Fashion the circuit's and the matched RBM's connected ratios inside their bands with the constant inside the Part AK band (the constant is the pattern's participation ratio, on a second dataset), the plain RBM's geometric means inside 0.87 to 1.15 with the full deviation below 1 again; at ratio 16 the connected ratios inside 3.3 to 4.9 and 0.204 to 0.30 with the full ratios inside 2.3 to 3.4 and 0.29 to 0.43 (the second-order shortfall grows with the ratio); the five-seed matched residual inside 1.04 to 1.10",
            "(B) the law holds and the constant does not move: Fashion's connected ratios inside their bands but the constant inside 0.27 to 0.31 on every layer (Part AK's law does not transfer from a planted pattern's I4 to a real mean mode's; the constant would then be set by something else, such as the bias factor or the mode's realized I4 at the peak, which is read beside)",
            "(C) a law fails on Fashion: the circuit's connected visible ratio near 1 (the layers follow a common N there) or the plain RBM's geometric means outside 0.87 to 1.15",
            "(D) the first transition on Fashion does not follow the mean mode (first_mode not 0): the row is read on the mode it follows, stated, and the constant's prediction is re-made from that mode's N IPR by amendment",
            "(E) the plain RBM's full geometric-mean deviation changes sign on Fashion (at or above 1): the MNIST 0.906 is data-dependent and the Letter cannot quote it as a property of the machine",
            "(F) at ratio 16 the full ratios sit at the own-size values 4 and 0.25 (no second-order term) or outside both bands; or the connected ratios fall outside 3.3 to 4.9 (the 49-spin layer too small for the law, read against Part AI's deficit)",
            "(G) the five-seed matched residual within one standard error of 1: Part AS's 7 to 8 percent was a one-seed fluctuation and the precision note reads 'no residual on real data'"],
        decision="Part 1 met when the circuit's connected ratios on Fashion sit inside 1.7 to 2.3 and 0.435 to 0.575, the matched RBM's within 10 percent of the circuit's, and the plain RBM's geometric means inside 0.87 to 1.15 (the constant's band and the sign test are read beside, not inside the decision); Part 2 met when the five-seed matched full residual's band is read (either outcome settles the note); Part 3 met when the circuit's connected ratios sit inside 3.3 to 4.9 and 0.204 to 0.30 and the matched RBM's within 10 percent of them; every ratio read against its 16 to 84 band",
        compute=dict(lanes="CPU only, single-thread torch, CUDA hidden; TWO lanes on logical cores 14 and 15 (taskset -c), one row list claimed by line index; nothing on the GPU; the coordinator file refreshed every 30 min",
                     order="the ten pilots (Fashion then ratio 16), Part 2's four rows, the dense rows at seeds 1 and 2 (Fashion then ratio 16), then every seed 0",
                     budget="about 4 to 5 lane-hours: a Fashion (196, 784) or (784, 196) circuit dense row 7 to 14 min (the pair scout's 805 / 389 s), the RBMs 2 to 3 min, a 2500-update pilot with 450 checkpoints 10 to 12 min on the circuit; a ratio-16 row (N 196) a few minutes",
                     cut_order=["the ratio-16 seed-0 rows", "the Fashion plain-RBM seed-0 row", "the ratio-16 seeds 1 and 2 of the matched RBM"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json", d["declared_at"])
    print(json.dumps(d["predictions"], indent=1, default=str)[:6000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended", d["amendments"][-1]["at"])


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def gather():
    """Every realization of the three pairs with its source: the landed (784, 196) rows (the swap scout's circuit and plain-RBM ft and pilot
    rows, the dense scout's matched-RBM dense rows), the landed (196, 784) rows (the pair scout's dense rows; its pilots cadence checks),
    this task's rows (Part 2's seeds 3 and 4 into the (196, 784) member; the Fashion and ratio-16 rows: a seed's dense row its realization,
    its pilot the cadence check). Returns the rows and the cadence checks."""
    rows = [r for r in DN.realizations_of(SRC_SWAP, "swap_scout") if r["nh"] == 196 and r["dataset"] == "mnist28"]
    rows += [r for r in DN.realizations_of(SRC_DENSE, "dense_scout") if r["nh"] == 196 and r["dataset"] == "mnist28"]
    rows += [r for r in DN.realizations_of(SRC_PAIR, "pair_scout") if r["nh"] == 784 and r["dataset"] == "mnist14"]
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
        if ds == "mnist28" and nh == 196:                   # the landed (784, 196) member (Part AS's reading)
            landed = [r for t in ("ft", "pilot", "ftd") for r in d.get(t, [])]
            if arm == "rbm_t":
                for r in landed:
                    r["source"] = "dense" if r["tag"] == "ftd" else "cadence_check"
            else:
                for r in landed:
                    r["source"] = "landed_" + r["tag"]
        else:                                               # (196, 784): the pair scout's dense rows and this task's; Fashion and ratio 16: this task's
            dense = d.get("ftd", []); pilots = d.get("pilot", [])
            for r in dense:
                r["source"] = "dense"
            for r in pilots:
                if dense:
                    r["source"] = "cadence_check"; check(r, dense[0])
                else:
                    r["source"] = "pilot"
    return rows, checks


def residual_of(et, ec):
    """The matched RBM's peaks over the circuit's on one member per quantity (geometric means; the log standard error propagated; sigmas
    from 1 and from Part T's band 1.05 to 1.09)."""
    out = {}
    for q in DN.Q:
        if et.get(q) and ec.get(q):
            la, lb = math.log(ec[q]["gmean"]), math.log(et[q]["gmean"]); se = math.sqrt((ec[q]["log_se"] or 0) ** 2 + (et[q]["log_se"] or 0) ** 2)
            out[q] = dict(rbm_t=et[q]["gmean"], circuit=ec[q]["gmean"], n_rbm_t=et[q]["n"], n_circuit=ec[q]["n"], ratio=math.exp(lb - la), log_se=se, ratio_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)],
                          sigmas_from_one=((lb - la) / se) if se else None, sigmas_from_part_t_low=((lb - la - math.log(1.05)) / se) if se else None, sigmas_from_part_t_high=((lb - la - math.log(1.09)) / se) if se else None,
                          inside_part_t=bool(1.05 <= math.exp(lb - la) <= 1.09), within_one_se_of_one=bool(abs(lb - la) <= se) if se else None)
    return out


def cmd_analyze(a):
    rows, checks = gather()
    decl = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    P_ = decl.get("predictions", {})
    rep = jload(ROOT / "data" / "data_report.json") if (ROOT / "data" / "data_report.json").exists() else {}
    table = DN.table_of(rows)
    # the MNIST (196, 784) member with the landed three seeds only (Part AS's reading) beside the five-seed one
    rows3 = [r for r in rows if not (r["dataset"] == "mnist14" and r["origin"] == "this_task")]
    table3 = DN.table_of(rows3)
    keyof = lambda shape, arm: f"{MEMBERS[shape][0]}_{arm}_nh{MEMBERS[shape][1]}"
    ratios = {}; clauses = {}
    for pair, (sa, sb) in PAIRS.items():
        ratios[pair] = {}
        for arm in PAIR_ARMS[pair]:
            rr = P.ratios_of(table, keyof(sa, arm), keyof(sb, arm), arm)
            if not rr:
                continue
            pred = P_.get(pair, {}).get({"paper": "circuit", "rbm_t": "matched_rbm", "rbm_pcd": "plain_rbm"}[arm], {}) if pair != "mnist" else {}
            if pred and pair == "fashion":
                rr.update(P.verdicts_of(rr, pred, arm))
            elif pair == "ratio16" and pred:
                rr.update(verdicts16(rr, pred))
            elif pair == "mnist":
                rr.update(P.verdicts_of(rr, jload(SRC_PAIR / "declared.json")["predictions"][{"paper": "circuit", "rbm_t": "matched_rbm", "rbm_pcd": "plain_rbm"}[arm]], arm))
            ratios[pair][arm] = rr
    mnist3 = {arm: P.ratios_of(table3, "mnist14_%s_nh784" % arm, "mnist28_%s_nh196" % arm, arm) for arm in ARMS3}
    # the matched RBM against the circuit per member
    matched = {}
    for pair, (sa, sb) in PAIRS.items():
        for shape in (sa, sb):
            et, ec = table.get(keyof(shape, "rbm_t")), table.get(keyof(shape, "paper"))
            if et and ec:
                matched[keyof(shape, "x")] = residual_of(et, ec)
        if "rbm_t" in ratios[pair] and "paper" in ratios[pair]:
            matched[f"ratios_{pair}"] = {q: dict(rbm_t=ratios[pair]["rbm_t"]["ratios"][q]["ratio"], circuit=ratios[pair]["paper"]["ratios"][q]["ratio"], rbm_t_over_circuit=ratios[pair]["rbm_t"]["ratios"][q]["ratio"] / ratios[pair]["paper"]["ratios"][q]["ratio"],
                                                within_10pct=bool(abs(math.log(ratios[pair]["rbm_t"]["ratios"][q]["ratio"] / ratios[pair]["paper"]["ratios"][q]["ratio"])) <= math.log(1.1))) for q in DN.Q if ratios[pair]["rbm_t"]["ratios"][q] and ratios[pair]["paper"]["ratios"][q]}
    # Part 2: the five-seed member against the three-seed one
    part2 = {}
    for arm in ("paper", "rbm_t"):
        e5, e3 = table.get(f"mnist14_{arm}_nh784"), table3.get(f"mnist14_{arm}_nh784")
        if e5 and e3:
            part2[arm] = dict(n_three=e3["n_resolved"], n_five=e5["n_resolved"], three={q: e3[q]["gmean"] for q in DN.Q if e3[q]}, five={q: dict(gmean=e5[q]["gmean"], log_se=e5[q]["log_se"], values=e5[q]["values"]) for q in DN.Q if e5[q]},
                             constants_five=dict(visible=e5["chiabs_v_over_sqrt_layer"], hidden=e5["chiabs_h_over_sqrt_layer"], full_visible=e5["chi_v_over_sqrt_layer"], full_hidden=e5["chi_h_over_sqrt_layer"]),
                             new_seeds={q: [dict(seed=x["seed"], value=x[q], over_three_seed_gmean=x[q] / e3[q]["gmean"]) for x in e5["realizations"] if x["seed"] in (3, 4) and x.get(q)] for q in DN.Q if e3[q]})
    if "mnist14_x_nh784" in matched:
        part2["matched_residual_five_seeds"] = matched["mnist14_x_nh784"]
        et3, ec3 = table3.get("mnist14_rbm_t_nh784"), table3.get("mnist14_paper_nh784")
        part2["matched_residual_three_seeds"] = residual_of(et3, ec3) if et3 and ec3 else None
        pp = P_.get("part2", {}).get("matched_full_residual", {}); band = pp.get("band", [1.04, 1.10])
        part2["clause"] = {q: dict(ratio=x["ratio"], band=band, inside=bool(band[0] <= x["ratio"] <= band[1]), within_one_se_of_one=x["within_one_se_of_one"], sigmas_from_one=x["sigmas_from_one"]) for q, x in matched["mnist14_x_nh784"].items() if q in ("chi_v", "chi_h")}
    # the constants with the mean mode's N IPR per member
    constants = {}
    for k, e in table.items():
        constants[k] = dict(arm=e["arm"], dataset=e["dataset"], n_v=e["n_v"], nh=e["nh"], n=e["n_resolved"], visible=e.get("chiabs_v_over_sqrt_layer"), hidden=e.get("chiabs_h_over_sqrt_layer"), full_visible=e.get("chi_v_over_sqrt_layer"), full_hidden=e.get("chi_h_over_sqrt_layer"),
                            mean_mode_n_ipr=rep.get(e["dataset"], {}).get("mean_mode_n_ipr"), frac_on=rep.get(e["dataset"], {}).get("frac_on"))
    split = {}
    for k, e in table.items():
        x = e["nh"] / e["n_v"]
        split[k] = dict(arm=e["arm"], dataset=e["dataset"], n_v=e["n_v"], nh=e["nh"], chih_over_chi=e["chih_over_chi_at_peak_mean"], sqrt_ratio=math.sqrt(x), mh_over_mv=e["mh_over_mv_at_peak_mean"], quarter_power=x ** -0.25,
                        slaving_lhs=e["slaving_lhs_mean"], slaving_rhs=e["slaving_rhs_mean"], slaving_ratio=(e["slaving_lhs_mean"] / e["slaving_rhs_mean"]) if e.get("slaving_rhs_mean") else None,
                        chiabsh_over_chiabs=e["chiabsh_over_chiabs_at_peak_mean"], first_modes=e["first_modes"], w_at_peak=e["w_v_mean"], tau=e["tau_v_mean"], step_at_peak=e["step_v_mean"], seconds=e["seconds_mean"])
    # the planted pair with the same estimator (Part AS's reading)
    prow = P.planted_pair(); ptable = DN.table_of(prow); pratios = {}
    for arm in ARMS3:
        rr = P.ratios_of(ptable, f"planted500_{arm}_nh2000", f"planted2000_{arm}_nh500", arm)
        if rr:
            pratios[arm] = rr
    # the clauses
    fpred = P_.get("fashion", {}); rpred = P_.get("ratio16", {})
    if "paper" in ratios.get("fashion", {}):
        v = ratios["fashion"]["paper"].get("verdicts", {}); ec = table.get("fashion14_paper_nh784", {}); eb = table.get("fashion28_paper_nh196", {})
        cb = fpred.get("circuit", {}).get("connected_constant", {}).get("band", [0.2, 0.28])
        cons = [ec.get("chiabs_v_over_sqrt_layer"), ec.get("chiabs_h_over_sqrt_layer"), eb.get("chiabs_v_over_sqrt_layer"), eb.get("chiabs_h_over_sqrt_layer")]
        clauses["fashion_circuit"] = dict(connected_visible=v.get("chiabs_v"), connected_hidden=v.get("chiabs_h"), full_visible=v.get("chi_v"), full_hidden=v.get("chi_h"),
                                          constant=dict(values=cons, band=cb, inside=bool(all(c is not None and cb[0] <= c <= cb[1] for c in cons)), inside_mnist_band=bool(all(c is not None and 0.27 <= c <= 0.31 for c in cons))),
                                          met=bool(v.get("chiabs_v", {}).get("inside") and v.get("chiabs_h", {}).get("inside")))
    if "rbm_t" in ratios.get("fashion", {}):
        v = ratios["fashion"]["rbm_t"].get("verdicts", {}); mr = matched.get("ratios_fashion", {})
        clauses["fashion_matched_rbm"] = dict(connected_visible=v.get("chiabs_v"), connected_hidden=v.get("chiabs_h"), within_10pct_of_circuit={q: mr.get(q, {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h")},
                                              peaks_within_10pct={k: {q: bool(abs(math.log(x["ratio"])) <= math.log(1.1)) for q, x in matched[k].items() if q.startswith("chiabs")} for k in ("fashion14_x_nh784", "fashion28_x_nh196") if k in matched},
                                              met=bool(v.get("chiabs_v", {}).get("inside") and v.get("chiabs_h", {}).get("inside") and all(mr.get(q, {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h"))))
    if "rbm_pcd" in ratios.get("fashion", {}):
        v = ratios["fashion"]["rbm_pcd"].get("verdicts", {}); g = ratios["fashion"]["rbm_pcd"]["geometric_mean"]
        sign = fpred.get("plain_rbm", {}).get("full_geometric_mean_sign", {})
        clauses["fashion_plain_rbm"] = dict(geometric_mean_full=v.get("geometric_mean_full"), geometric_mean_connected=v.get("geometric_mean_connected"), visible=v.get("chiabs_v"), hidden=v.get("chiabs_h"),
                                            full_sign=dict(ratio=g.get("full", {}).get("ratio"), ratio_16_84=g.get("full", {}).get("ratio_16_84"), predicted=sign.get("predicted"), below_one=bool(g.get("full", {}).get("ratio", 1) < 1),
                                                           below_one_by_more_than_one_se=bool(g.get("full", {}).get("ratio_16_84", [1, 1])[1] < 1), mnist_value=jload(SRC_PAIR / "analysis.json")["ratios"]["rbm_pcd"]["geometric_mean"]["full"]["ratio"]),
                                            met=bool(v.get("geometric_mean_full", {}).get("inside") and v.get("geometric_mean_connected", {}).get("inside")))
    clauses["part1_met"] = bool(clauses.get("fashion_circuit", {}).get("met") and clauses.get("fashion_matched_rbm", {}).get("met") and clauses.get("fashion_plain_rbm", {}).get("met"))
    if "paper" in ratios.get("ratio16", {}):
        v = ratios["ratio16"]["paper"].get("verdicts", {}); mr = matched.get("ratios_ratio16", {}); vt = ratios["ratio16"].get("rbm_t", {}).get("verdicts", {})
        clauses["ratio16_circuit"] = dict(connected_visible=v.get("chiabs_v"), connected_hidden=v.get("chiabs_h"), full_visible=v.get("chi_v"), full_hidden=v.get("chi_h"),
                                          shortfall_full_over_own_size=dict(visible=ratios["ratio16"]["paper"]["ratios"]["chi_v"]["ratio"] / 4.0 if ratios["ratio16"]["paper"]["ratios"].get("chi_v") else None, ratio4_mnist=ratios["mnist"]["paper"]["ratios"]["chi_v"]["ratio"] / 2.0 if ratios.get("mnist", {}).get("paper") else None),
                                          met=bool(v.get("chiabs_v", {}).get("inside") and v.get("chiabs_h", {}).get("inside")))
        clauses["ratio16_matched_rbm"] = dict(connected_visible=vt.get("chiabs_v"), connected_hidden=vt.get("chiabs_h"), within_10pct_of_circuit={q: mr.get(q, {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h")},
                                              met=bool(vt.get("chiabs_v", {}).get("inside") and vt.get("chiabs_h", {}).get("inside") and all(mr.get(q, {}).get("within_10pct") for q in ("chiabs_v", "chiabs_h"))))
        clauses["part3_met"] = bool(clauses["ratio16_circuit"]["met"] and clauses["ratio16_matched_rbm"]["met"])
    clauses["part2_read"] = bool(part2.get("clause"))
    res = dict(table=table, table_three_seed_mnist=table3, ratios=ratios, mnist_three_seed_ratios=mnist3, matched=matched, part2=part2, constants=constants, split=split, cadence_checks=checks, planted=dict(table=ptable, ratios=pratios), clauses=clauses,
               realizations=[{k: v for k, v in r.items() if not k.startswith("_")} for r in rows], planted_realizations=[{k: v for k, v in r.items() if not k.startswith("_")} for r in prow],
               note="first-transition peaks along u1 (visible, N_v chi, paramagnet 1) and v1 (hidden, N_h chi^h), full and connected; Part Q's estimator through the pair scout's code; every swap ratio is the larger-N_v member over the smaller; a seed's dense row is its realization and its pilot the cadence check; Part 2's seeds 3 and 4 enter the MNIST (196, 784) member beside the pair scout's seeds 0 to 2 (table) and are left out of table_three_seed_mnist",
               written=utcnow())
    jdump(res, ROOT / "analysis.json")
    write_tables(res)


def three_pair_ratios(table, pairs=None, arms=None, members=None):
    """The swap ratios of every pair (b over a, the larger-N_v member over the smaller) per arm from a peak table keyed
    `<dataset>_<arm>_nh<N_h>`, through the pair scout's `ratios_of` (the four per-quantity ratios with their propagated log standard
    errors and 16 to 84 bands, the geometric means over the layers); no verdict (the analysis adds the declared bands per pair).
    `members` maps a shape name to its (dataset, N_h); a pair whose member is absent from the table is skipped."""
    pairs = PAIRS if pairs is None else pairs; arms = PAIR_ARMS if arms is None else arms; members = MEMBERS if members is None else members
    keyof = lambda shape, arm: f"{members[shape][0]}_{arm}_nh{members[shape][1]}"                           # noqa: E731
    out = {}
    for pair, (sa, sb) in pairs.items():
        out[pair] = {}
        for arm in arms[pair]:
            rr = P.ratios_of(table, keyof(sa, arm), keyof(sb, arm), arm)
            if rr:
                out[pair][arm] = rr
    return out


def layer_exponent(c_large, c_small, x):
    """A layer's connected constant (its peak per sqrt(N_layer)) read between the two members of a swap pair as an exponent on the layer
    ratio x: ln(c_large / c_small) / ln x, with c_large the constant on the member where that layer is x times the other one and c_small
    on the member where it is 1 / x of it. This is the convention of the report's connected-constant exponents (the hidden layer's
    0.054 on MNIST at ratio 4, 0.041 on Fashion, 0.073 at ratio 16, the visible layer's -0.02 to +0.02); the full swap moves the layer
    ratio by x^2, so the exponent on N_h / N_v across the whole swap is half this number, the convention the report used for the FULL
    peaks' hidden exponent (0.10 to 0.13, read with ln x^2 as `layer_exponent(c_large, c_small, x * x)`). Name the convention beside
    any quoted value."""
    return math.log(c_large / c_small) / math.log(x)


def verdicts16(rr, pred):
    """The ratio-16 verdicts: own size 4 and 1/4 on the connected observable; the declared bands on every quantity; the N-based laws 1."""
    own = dict(chi_v=4.0, chi_h=0.25, chiabs_v=4.0, chiabs_h=0.25); nb = dict(chi_v=1.0, chi_h=1.0, chiabs_v=1.0, chiabs_h=1.0)
    bands = dict(chiabs_v=pred["connected_visible_ratio"]["band"], chiabs_h=pred["connected_hidden_ratio"]["band"], chi_v=pred["full_visible_ratio"]["band"], chi_h=pred["full_hidden_ratio"]["band"])
    out = {}
    for q in DN.Q:
        r = rr["ratios"][q]
        if r:
            out[q] = dict(band=bands[q], inside=bool(bands[q][0] <= r["ratio"] <= bands[q][1]), sigmas_from_own_size=((r["log_ratio"] - math.log(own[q])) / r["log_se"]) if r["log_se"] else None,
                          sigmas_from_n_based=((r["log_ratio"] - math.log(nb[q])) / r["log_se"]) if r["log_se"] else None, predicted=pred[{"chi_v": "full_visible_ratio", "chi_h": "full_hidden_ratio", "chiabs_v": "connected_visible_ratio", "chiabs_h": "connected_hidden_ratio"}[q]]["value"])
    for form, g in rr["geometric_mean"].items():
        out[f"geometric_mean_{form}"] = dict(band=[0.8, 1.25], inside=bool(0.8 <= g["ratio"] <= 1.25), sigmas_from_one=(math.log(g["ratio"]) / g["log_se"]) if g["log_se"] else None)
    return dict(verdicts=out, own_size_prediction=own, n_based_prediction=nb)


f3 = P.f3
_shape = P._shape


def write_tables(res):
    table, ratios, split, checks, matched, part2, cons = res["table"], res["ratios"], res["split"], res["cadence_checks"], res["matched"], res["part2"], res["constants"]
    order = {"paper": 0, "rbm_t": 1, "rbm_pcd": 2}; dso = {"fashion14": 0, "fashion28": 1, "mnist14": 2, "mnist28": 3, "mnist7": 4}
    L = [f"# The real-data panel completed: Fashion-MNIST, five seeds at MNIST (196, 784), the ratio-16 pair (analysis.json; written {res['written']})", "",
         "## 1. Per machine and member (geometric mean over the resolved realizations; log sd in parentheses; sources: dense = chi at every update through the rise; landed_ft / landed_pilot = Part AM's cadence-5 and cadence-10 rows)", "",
         "| pair | machine | (N_v, N_h) | n | sources | visible peak N_v chi [realizations] | / sqrt(N_v) | hidden peak N_h chi^h | / sqrt(N_h) | connected visible | / sqrt(N_v) | connected hidden | / sqrt(N_h) | mean-mode N IPR | chi^h / chi at the peak | K = m_h / m_v | slaving lhs / rhs | w_eff at peak | tau | step at peak | first mode | seconds per row |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pair_of = lambda e: "fashion" if e["dataset"].startswith("fashion") else ("ratio16" if (e["dataset"], e["nh"]) in (("mnist7", 784), ("mnist28", 49)) else "mnist")
    for key, e in sorted(table.items(), key=lambda kv: ({"fashion": 0, "mnist": 1, "ratio16": 2}[pair_of(kv[1])], order[kv[1]["arm"]], -kv[1]["n_v"])):
        if not e["chi_v"]:
            L.append(f"| {pair_of(e)} | {ARM_NAME[e['arm']]} | {_shape(e)} | 0 | - | no resolved realization | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - | - |"); continue
        vals = ", ".join(f"{v:.1f} ({x['source']}, s{x['seed']})" for v, x in zip(e["chi_v"]["values"], [x for x in e["realizations"] if not x["under_resolved"]]))
        sp = split[key]; c = cons[key]
        L.append(f"| {pair_of(e)} | {ARM_NAME[e['arm']]} | {_shape(e)} | {e['n_resolved']} | {', '.join(e['sources'])} | {e['chi_v']['gmean']:.1f} ({f3(e['chi_v']['log_sd'], '{:.3f}')}) [{vals}] | {f3(e['chi_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chi_h'] and e['chi_h']['gmean'], '{:.1f}')} ({f3(e['chi_h'] and e['chi_h']['log_sd'], '{:.3f}')}) | {f3(e['chi_h_over_sqrt_layer'], '{:.3f}')} | {f3(e['chiabs_v'] and e['chiabs_v']['gmean'], '{:.2f}')} | {f3(e['chiabs_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f3(e['chiabs_h'] and e['chiabs_h']['gmean'], '{:.2f}')} | {f3(e['chiabs_h_over_sqrt_layer'], '{:.3f}')} | {f3(c['mean_mode_n_ipr'], '{:.2f}')} | {f3(e['chih_over_chi_at_peak_mean'], '{:.3f}')} | {f3(e['mh_over_mv_at_peak_mean'], '{:.3f}')} | {f3(sp['slaving_ratio'], '{:.3f}')} | {f3(e['w_v_mean'], '{:.3f}')} | {f3(e['tau_v_mean'], '{:.1f}')} | {f3(e['step_v_mean'], '{:.0f}')} | {e['first_modes']} | {f3(e['seconds_mean'], '{:.0f}')} |")
    L += ["", "## 2. The swap ratios (the larger-N_v member over the smaller; analysis.json ratios); own size: visible 2 (ratio 4 pairs) or 4 (ratio 16), hidden the inverse; the N-based laws (equal harmonic means): 1", "",
          "| pair | machine | quantity | peak, small-N_v member | peak, large-N_v member | ratio | 16 to 84 | own size | declared band | predicted | inside | sigmas from own size | sigmas from N-based |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for pair in ("fashion", "mnist", "ratio16"):
        for arm in ARMS3:
            rr = ratios.get(pair, {}).get(arm)
            if not rr:
                continue
            for q in DN.Q:
                r = rr["ratios"][q]; v = rr.get("verdicts", {}).get(q, {})
                if r:
                    L.append(f"| {pair} | {arm} | {q} | {r['a']:.2f} | {r['b']:.2f} | {r['ratio']:.3f} | {r['ratio_16_84'][0]:.3f} to {r['ratio_16_84'][1]:.3f} | {rr.get('own_size_prediction', {}).get(q, '-')} | {v.get('band', '-')} | {f3(v.get('predicted'), '{:.2f}')} | {v.get('inside', '-')} | {f3(v.get('sigmas_from_own_size'), '{:+.1f}')} | {f3(v.get('sigmas_from_n_based'), '{:+.1f}')} |")
            for form, g in rr["geometric_mean"].items():
                v = rr.get("verdicts", {}).get(f"geometric_mean_{form}", {})
                L.append(f"| {pair} | {arm} | geometric mean, {form} | {g['a']:.2f} | {g['b']:.2f} | {g['ratio']:.3f} | {g['ratio_16_84'][0]:.3f} to {g['ratio_16_84'][1]:.3f} | 1 | {v.get('band', '-')} | - | {v.get('inside', '-')} | - | {f3(v.get('sigmas_from_one'), '{:+.1f}')} |")
    L += ["", "## 3. The matched RBM against the circuit per member (analysis.json matched): rbm_t over circuit, geometric means, 16 to 84 band, sigmas from 1", "",
          "| member | quantity | circuit (n) | rbm_t (n) | ratio | 16 to 84 | sigmas from 1 | inside Part T's 1.05 to 1.09 |", "|---|---|---|---|---|---|---|---|"]
    for k in sorted(k for k in matched if not k.startswith("ratios_")):
        for q, x in matched[k].items():
            L.append(f"| {k.replace('_x_', ' ')} | {q} | {x['circuit']:.2f} ({x['n_circuit']}) | {x['rbm_t']:.2f} ({x['n_rbm_t']}) | {x['ratio']:.3f} | {x['ratio_16_84'][0]:.3f} to {x['ratio_16_84'][1]:.3f} | {f3(x['sigmas_from_one'], '{:+.1f}')} | {x['inside_part_t']} |")
    if part2:
        L += ["", "## 4. Part 2: MNIST (196, 784) at five seeds (analysis.json part2)", ""]
        for arm in ("paper", "rbm_t"):
            p2 = part2.get(arm)
            if p2:
                L.append(f"- {ARM_NAME[arm]}: three-seed geometric means " + ", ".join(f"{q} {v:.2f}" for q, v in p2["three"].items()) + "; five-seed " + ", ".join(f"{q} {v['gmean']:.2f} (log se {f3(v['log_se'], '{:.3f}')})" for q, v in p2["five"].items())
                         + "; seeds 3 and 4 over the three-seed mean: " + ", ".join(f"{q} " + "/".join(f"{x['over_three_seed_gmean']:.3f}" for x in xs) for q, xs in p2["new_seeds"].items()) + f"; constants five-seed visible {p2['constants_five']['visible']:.3f}, hidden {p2['constants_five']['hidden']:.3f}")
        if part2.get("clause"):
            for q, x in part2["clause"].items():
                L.append(f"- matched RBM full residual {q} with five seeds: {x['ratio']:.3f}, band {x['band']}, inside {x['inside']}, within one se of 1 {x['within_one_se_of_one']}, sigmas from 1 {f3(x['sigmas_from_one'], '{:+.1f}')}")
        if part2.get("matched_residual_three_seeds"):
            L.append("- the three-seed residual (Part AS): " + ", ".join(f"{q} {x['ratio']:.3f} ({x['ratio_16_84'][0]:.3f} to {x['ratio_16_84'][1]:.3f})" for q, x in part2["matched_residual_three_seeds"].items()))
    L += ["", "## 5. Cadence checks (dense seed-0 row over its cadence-5 pilot)", "", "| machine | (N_v, N_h) | seed | coarse points in rise | dense points in rise | visible full | visible connected | hidden full | hidden connected | step at peak coarse / dense |", "|---|---|---|---|---|---|---|---|---|---|"]
    for c in sorted(checks, key=lambda c: (dso.get(c["dataset"], 9), order[c["arm"]], c["seed"])):
        L.append(f"| {c['arm']} | ({c['n_v']}, {c['nh']}) | {c['seed']} | {c['coarse']['n_points_in_rise']} | {c['dense']['n_points_in_rise']} | {c['dense_over_coarse']:.3f} | {c['dense_over_coarse_connected']:.3f} | {f3(c['dense_over_coarse_hidden'], '{:.3f}')} | {f3(c['dense_over_coarse_connected_hidden'], '{:.3f}')} | {c['coarse']['step_at_peak']} / {c['dense']['step_at_peak']} |")
    L += ["", "## 6. Clauses (analysis.json clauses)", "", "```", json.dumps(res["clauses"], indent=1, default=str), "```"]
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:4])); print("tables written", ROOT / "tables.md")


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); table = res["table"]; pl = res["planted"]
    rows, _ = gather()
    colors = {"visible": "C0", "hidden": "C3"}
    blocks = [(pl["table"], "planted two-mode data (Part Q, Part T): (500, 2000) / (2000, 500), harmonic mean 800", 800.0, None),
              ({k: e for k, e in table.items() if k.startswith("mnist14_") or k.startswith("mnist28_") and e["nh"] == 196}, "binarized MNIST (Part AS plus seeds 3, 4): (196, 784) / (784, 196), harmonic mean 313.6", M.harmonic_mean(196, 784), None),
              ({k: e for k, e in table.items() if k.startswith("fashion")}, "binarized Fashion-MNIST (this task): (196, 784) / (784, 196), harmonic mean 313.6", M.harmonic_mean(196, 784), None),
              ({k: e for k, e in table.items() if (e["dataset"], e["nh"]) in (("mnist7", 784), ("mnist28", 49))}, "binarized MNIST at ratio 16 (this task): (49, 784) / (784, 49), harmonic mean 95.0", M.harmonic_mean(49, 784), None)]
    for form, qv, qh, ylabel in (("connected", "chiabs_v", "chiabs_h", "first-transition peak, connected within-well chi"), ("full", "chi_v", "chi_h", "first-transition peak, full chi along u1 (paramagnet 1)")):
        fig, ax = plt.subplots(4, 3, figsize=(16, 17), squeeze=False)
        for i, (tab, title_row, hm_x, _) in enumerate(blocks):
            for j, arm in enumerate(ARMS3):
                x = ax[i, j]
                es = [e for e in tab.values() if e["arm"] == arm and e.get(qv) and e.get(qh)]
                for e in sorted(es, key=lambda e: e["n_v"]):
                    first = e["n_v"] == min(ee["n_v"] for ee in es)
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
                if es and form == "connected":
                    cs = np.exp(np.mean([math.log(e[qv]["gmean"] / math.sqrt(e["n_v"])) for e in es] + [math.log(e[qh]["gmean"] / math.sqrt(e["nh"])) for e in es]))
                    Ns = np.array([30.0, 5000.0]); x.plot(Ns, cs * np.sqrt(Ns), ":", color="k", lw=1, label=f"own-size law: {cs:.3f} sqrt(N_layer) (this block's constant)")
                if arm == "rbm_pcd" and es:
                    x.axvline(hm_x, color="C2", ls="--", lw=0.8)
                x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel("size of the layer the peak is read on"); x.set_ylabel(ylabel)
                x.set_title(f"{ARM_NAME[arm]}" + ("" if es else " (no rows)"), fontsize=9); x.grid(alpha=0.3, which="both"); x.legend(fontsize=6.5, loc="upper left")
            ax[i, 0].text(-0.12, 1.08, title_row, transform=ax[i, 0].transAxes, fontsize=9, fontweight="bold")
        fig.suptitle(f"the swapped pair on planted data and on three real pairs, {form} peaks: the circuit and the matched RBM read each layer against its own size, the plain RBM's geometric mean sits at the common harmonic mean", fontsize=9)
        fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(ROOT / "figures" / f"panel_{form}.png", dpi=120); plt.close(fig)
    # the ratios against the laws per pair
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.8))
    mc = {"paper": "C0", "rbm_t": "C1", "rbm_pcd": "C2"}
    for p_i, pair in enumerate(("fashion", "mnist", "ratio16")):
        x = ax[p_i]; labels = []; k = 0
        ownv = 4.0 if pair == "ratio16" else 2.0
        for arm in ARMS3:
            rr = res["ratios"].get(pair, {}).get(arm)
            if not rr:
                continue
            for q in list(DN.Q) + ["geometric_mean_full", "geometric_mean_connected"]:
                r = rr["ratios"].get(q) if q in DN.Q else rr["geometric_mean"].get(q.split("_")[-1])
                if not r:
                    continue
                x.errorbar(k, r["ratio"], yerr=[[r["ratio"] - r["ratio_16_84"][0]], [r["ratio_16_84"][1] - r["ratio"]]], fmt="o", color=mc[arm], capsize=3, label=ARM_NAME[arm] if q == "chi_v" else None)
                own = {"chi_v": ownv, "chi_h": 1 / ownv, "chiabs_v": ownv, "chiabs_h": 1 / ownv}.get(q, 1.0)
                if arm != "rbm_pcd":
                    x.plot(k, own, "_", color="k", ms=18, mew=2, label="own-size law (circuit, matched RBM)" if k == 0 else None)
                x.plot(k, 1.0, "_", color="C3", ms=18, mew=1.5, label="N-based laws (equal harmonic means)" if k == 0 else None)
                labels.append(f"{arm}\n{q.replace('geometric_mean_', 'gm ')}"); k += 1
        x.set_xticks(range(len(labels))); x.set_xticklabels(labels, fontsize=6); x.set_yscale("log"); x.set_yticks([0.25, 0.5, 1, 2, 4]); x.set_yticklabels(["0.25", "0.5", "1", "2", "4"]); x.grid(alpha=0.3, axis="y"); x.legend(fontsize=6.5)
        x.set_title({"fashion": "Fashion (784, 196) over (196, 784)", "mnist": "MNIST (784, 196) over (196, 784), five seeds at (196, 784)", "ratio16": "MNIST ratio 16: (784, 49) over (49, 784)"}[pair], fontsize=9); x.set_ylabel("peak ratio, 16 to 84 band")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "ratios.png", dpi=130); plt.close(fig)
    # the rises per (pair member, machine), this task's rows
    members = [("fashion14", 784), ("fashion28", 196), ("mnist7", 784), ("mnist28", 49), ("mnist14", 784)]
    fig, ax = plt.subplots(len(members), 3, figsize=(16, 3.6 * len(members)), squeeze=False)
    for i, (ds, nh) in enumerate(members):
        for j, arm in enumerate(ARMS3):
            x = ax[i, j]
            for r in rows:
                if r["arm"] != arm or r["dataset"] != ds or r["nh"] != nh or not r["peak_first"] or r["origin"] not in ("this_task", "pair_scout"):
                    continue
                c = r["_curve"]; fin = np.isfinite(c["chi_first"]); ls = "-" if r["source"] == "dense" else ":"
                ln, = x.plot(c["w"][fin], c["chi"][fin], ls, marker="o" if r["source"] == "dense" else ".", ms=2, lw=0.9, label=f"seed {r['seed']} ({r['source']}, {r['origin']}): visible {r['peak_first']['chi_peak']:.1f}")
                if "chih" in c:
                    x.plot(c["w"][fin], c["chih"][fin], ls, marker="x", ms=2.5, lw=0.6, color=ln.get_color(), alpha=0.6, label=f"seed {r['seed']}: hidden {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            x.axvline(1.0, color="k", ls=":", lw=0.8); x.set_yscale("log"); x.set_xlim(0.6, 1.6); x.set_xlabel("effective coupling w_eff of the top mode"); x.set_ylabel("N_v chi (circles), N_h chi^h (crosses)")
            x.set_title(f"{arm}, {ds} ({N_V[ds]}, {nh})", fontsize=8); x.legend(fontsize=5)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "rises.png", dpi=110); plt.close(fig)
    # the cadence checks
    cc = res["cadence_checks"]
    cc = [c for c in cc if c["coarse_origin"] == "this_task"]
    if cc:
        keys = sorted({(c["arm"], c["dataset"], c["nh"], c["seed"]) for c in cc}, key=lambda t: (t[1], P.order_arm(t[0]), t[3]))
        ncol = 4; nrow = int(math.ceil(len(keys) / ncol))
        fig, ax = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 4 * nrow), squeeze=False)
        for j, (arm, ds, nh, seed) in enumerate(keys):
            x = ax[j // ncol, j % ncol]
            for r in rows:
                if r["arm"] != arm or r["dataset"] != ds or r["nh"] != nh or r["seed"] != seed or not r["peak_first"] or r["origin"] != "this_task":
                    continue
                c = r["_curve"]; dense = r["tag"] == "ftd"
                x.plot(c["step"], c["chi"], "o-" if dense else "s:", ms=2.5 if dense else 4, lw=0.8, label=f"{r['tag']}: visible peak {r['peak_first']['chi_peak']:.1f} at step {r['peak_first']['step_at_peak']}")
                if "chih" in c:
                    x.plot(c["step"], c["chih"], "x-" if dense else "x:", ms=2.5, lw=0.6, alpha=0.6, label=f"{r['tag']}: hidden peak {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            pk = [r["peak_first"]["step_at_peak"] for r in rows if r["arm"] == arm and r["dataset"] == ds and r["nh"] == nh and r["seed"] == seed and r["peak_first"] and r["origin"] == "this_task"]
            if pk:
                x.set_xlim(max(0, min(pk) - 300), max(pk) + 200)
            x.set_yscale("log"); x.set_xlabel("update"); x.set_ylabel("N_v chi, N_h chi^h"); x.set_title(f"{arm} {ds} ({N_V[ds]}, {nh}), seed {seed}: dense against cadence 5", fontsize=8); x.legend(fontsize=5.5)
        for j in range(len(keys), nrow * ncol):
            ax[j // ncol, j % ncol].axis("off")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "cadence_checks.png", dpi=120); plt.close(fig)
    print("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# coordination and status
# ---------------------------------------------------------------------------------------------------------------------
def live_rows():
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-fc", "[e]4_fss_realpanel.py (pilot|run) "], capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return 0


def cmd_coord(a):
    d = dict(agent="clln_edges_fss_realpanel_agent",
             task="clln-edges E4 (task clln-e4-fss-realpanel): the real-data panel completed (the Fashion-MNIST pair, five seeds at MNIST (196, 784), the ratio-16 pair); CPU only, single-thread torch, two lanes on logical cores 14 and 15, no GPU process",
             proc_pattern="e4_fss_realpanel.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else max(int(a.cpu), live_rows()), gpu_procs=0, gpu_note="none: CPU only by the brief", lanes="logical cores 14 and 15"),
             granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="logical cores 14 and 15 only (the RKM priority suspends the pace rules for this scout)"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the paper's real-data panel on a second dataset; rows of minutes")
    jdump(d, COORD); print("wrote", COORD)


def cmd_status(a):
    """One line per landed row of this task (the lane logs are the record of the running ones)."""
    n = 0
    for p in sorted((ROOT / "runs").glob("*/log.txt")):
        txt = open(p).read(); done = "done" in txt
        n += done
        print(p.parent.name, "done" if done else "running", txt.strip().splitlines()[-1][:100] if txt.strip() else "")
    print("landed rows", n)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("setup", "declare", "schedule", "figures", "queue", "analyze", "status"):
        sub.add_parser(name)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS3)); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default="", help="chi schedule as until:every,..."); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS3))
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default="ftd"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=2)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
