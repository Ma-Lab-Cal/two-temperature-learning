"""Task clln-e4-rkm-reseed: more draws for the RKM thread's three-draw claims (docs/E4_PHASE.md Parts N to BE), each row the landed row's own
configuration with only the seed or the realization changed, run through the landed driver it belongs to, installed under this task's root.

Groups (results under results/e4_rkm_reseed/<group>/; the source driver's `install()` runs first, then every module ROOT the source set to its own
root is moved to the group's subroot, and `restore()` undoes both; the source's schedule, rates and data report are copied in by `setup`):
  swap2000   experiments/e4_fss_n4000.py (Part BD): realizations 3 and 4 of the N 2000 swap pair (1000, 4000) / (4000, 1000), the circuit and the
             plain RBM, the landed ft schedule (pilots/schedule.json keys *_ft)
  heat2000   experiments/e4_rkm_dissip_size.py (Part BE): seeds 3 and 4 of the circuit at N 2000 on both ratio-4 shapes (n2000_a, n2000_b)
  mnist14    experiments/e4_fss_realpanel.py (Parts AS, AX): seeds 5 to 9 of the circuit and the matched RBM at MNIST (196, 784), tag ftd
  fashion    experiments/e4_fss_realpanel.py (Part AX): seeds 3 and 4 of the circuit, the matched RBM and the plain RBM on both Fashion members
  long4000   experiments/e4_fss_swap3.py (the swap3 scout, landing branch fm/clln-e4-fss-swap3-land): the 3000-sweep long chain on the size-reach
             scout's seed 2 N 4000 diagonal rows of both machines (the swap3 scout read seed 1)
  swap4000   experiments/e4_fss_swap3.py: the second realization (seed 1) of the N 4000 swap pair (2000, 8000) / (8000, 2000), the circuit and the
             matched RBM, tag ftd (the swap3 scout's follow-up 2)
  heat4000   experiments/e4_rkm_dissip_size.py: seed 1 of the circuit at N 4000 on both shapes (the dissipation size-reach scout's follow-up 3)
  diag4000   experiments/e4_fss_n4000.py: realizations 3 and 4 of the plain RBM on the N 4000 diagonal (Part BD's overturn of its 0.086 spread)

Commands: setup | bench | declare | amend | plan | run --row R | lane --core K | queue | analyze | figures | coord | status
Compute: CPU only, one single-thread lane per core on logical cores 3, 6, 7, 8, 13, 16, 24, 25 (taskset per row), CUDA hidden.
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_rkm_reseed"
ROOT = results_dir(EXP)
REPO = Path(__file__).resolve().parents[1]
PY = "python"
COORD = Path("coord/clln_edges_rkm_reseed_agent.json")
CORES = [3, 6, 7, 8, 13, 16, 24, 25]

GROUPS = {
    "swap2000": dict(module="experiments.e4_fss_n4000", source="e4_fss_n4000", kind="O_run", part="BD"),
    "heat2000": dict(module="experiments.e4_rkm_dissip_size", source="e4_rkm_dissip_size", kind="DS_run", part="BE"),
    "mnist14": dict(module="experiments.e4_fss_realpanel", source="e4_fss_realpanel", kind="R_run", part="AS/AX"),
    "fashion": dict(module="experiments.e4_fss_realpanel", source="e4_fss_realpanel", kind="R_run", part="AX"),
    "long4000": dict(module="experiments.e4_fss_swap3", source="e4_fss_swap3", kind="S3_long", part="swap3"),
    "long2000": dict(module="experiments.e4_fss_swap3", source="e4_fss_swap3", kind="S3_long", part="swap3"),
    "swap4000": dict(module="experiments.e4_fss_swap3", source="e4_fss_swap3", kind="S3_run", part="swap3"),
    "heat4000": dict(module="experiments.e4_rkm_dissip_size", source="e4_rkm_dissip_size", kind="DS_run", part="BE"),
    "diag4000": dict(module="experiments.e4_fss_n4000", source="e4_fss_n4000", kind="O_run", part="BD"),
}
# the new long-chain rows (the swap3 driver's LONG_ROWS keys): the size-reach scout's seed 2 N 4000 diagonal rows
LONG_NEW = {"c4000s2": ("e4_fss_n4000", "planted4000_paper_nh4000_s2_ft"), "r4000s2": ("e4_fss_n4000", "planted4000_rbm_pcd_nh4000_s2_ft"),
            # amendment 1: the N 2000 swap pair's seed 2 rows read with the long chain (the swap3 scout read seed 1: c2000s, e2000)
            "c2000s_s2": ("e4_fss_n4000", "planted1000_paper_nh4000_s2_ft"), "e2000_s2": ("e4_fss_n4000", "planted4000_paper_nh1000_s2_ft"),
            # amendment 2: the N 4000 swap pair's seed 1 dense rows of this task read with the long chain (the swap3 scout read seed 0: f4000, g4000)
            "g4000_s1": ("e4_rkm_reseed/swap4000", "planted8000_paper_nh2000_s1_ftd"), "f4000_s1": ("e4_rkm_reseed/swap4000", "planted2000_paper_nh8000_s1_ftd")}


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def jdump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def jload(path):
    with open(path) as f:
        return json.load(f)


# ---------------------------------------------------------------------------------------------------------------------
# the plan: every row, in the declared priority order (the brief's items 1 to 6)
# ---------------------------------------------------------------------------------------------------------------------
def plan_rows():
    rows = []

    def add(group, item, rid, **kw):
        rows.append(dict(id=rid, group=group, item=item, **kw))
    for s in (3, 4):                                    # item 1: the N 2000 swap pair, circuit
        for sh in ("e", "c"):
            add("swap2000", 1, f"swap2000_{sh}_paper_s{s}", shape=sh, arm="paper", seed=s, tag="ft")
    for s in (3, 4):                                    # item 2: the heat law at N 2000
        for sh in ("n2000_a", "n2000_b"):
            add("heat2000", 2, f"heat2000_{sh}_paper_s{s}", shape=sh, arm="paper", seed=s, tag="")
    add("long4000", 5, "long4000_c4000s2", row="c4000s2")                 # item 5 (long rows started early)
    for sh in ("g", "f"):                               # item 6: the N 4000 swap pair, second realization, circuit
        add("swap4000", 6, f"swap4000_{sh}_paper_s1", shape=sh, arm="paper", seed=1, tag="ftd")
    for sh in ("n4000_b", "n4000_a"):                   # item 6: the heat law at N 4000, a second seed
        add("heat4000", 6, f"heat4000_{sh}_paper_s1", shape=sh, arm="paper", seed=1, tag="")
    for s in (3, 4):                                    # item 1: the N 2000 swap pair, plain RBM
        for sh in ("e", "c"):
            add("swap2000", 1, f"swap2000_{sh}_rbm_pcd_s{s}", shape=sh, arm="rbm_pcd", seed=s, tag="ft")
    for s in (5, 6, 7, 8, 9):                           # item 3: MNIST (196, 784)
        add("mnist14", 3, f"mnist14_paper_s{s}", shape="m14_h784", arm="paper", seed=s, tag="ftd")
        add("mnist14", 3, f"mnist14_rbm_t_s{s}", shape="m14_h784", arm="rbm_t", seed=s, tag="ftd")
    for s in (3, 4):                                    # item 4: the Fashion pair
        for sh in ("f14_h784", "f28_h196"):
            for arm in ("paper", "rbm_t", "rbm_pcd"):
                add("fashion", 4, f"fashion_{sh}_{arm}_s{s}", shape=sh, arm=arm, seed=s, tag="ftd")
    add("long4000", 5, "long4000_r4000s2", row="r4000s2")
    for sh in ("g", "f"):                               # item 6: the matched RBM beside the N 4000 swap pair
        add("swap4000", 6, f"swap4000_{sh}_rbm_t_s1", shape=sh, arm="rbm_t", seed=1, tag="ftd")
    for s in (3, 4):                                    # item 6: the N 4000 diagonal, plain RBM
        add("diag4000", 6, f"diag4000_rbm_pcd_s{s}", shape="d4000", arm="rbm_pcd", seed=s, tag="ft")
    # amendment 1 (declared.json): appended after the declared 40 rows
    add("long2000", 6, "long2000_c2000s_s2", row="c2000s_s2")
    add("long2000", 6, "long2000_e2000_s2", row="e2000_s2")
    for s in (3, 4):
        add("diag4000", 6, f"diag4000_paper_s{s}", shape="d4000", arm="paper", seed=s, tag="ft")
    # amendment 2
    for sh in ("n4000_b", "n4000_a"):
        add("heat4000", 6, f"heat4000_{sh}_paper_s2", shape=sh, arm="paper", seed=2, tag="")
    add("long4000", 6, "long4000_g4000_s1", row="g4000_s1")
    add("long4000", 6, "long4000_f4000_s1", row="f4000_s1")
    # amendment 3: a third realization of the N 4000 swap pair
    for arm in ("paper", "rbm_t"):
        for sh in ("g", "f"):
            add("swap4000", 6, f"swap4000_{sh}_{arm}_s2", shape=sh, arm=arm, seed=2, tag="ftd")
    # amendment 4: seeds 10 to 19 at MNIST (196, 784)
    for s in range(10, 20):
        add("mnist14", 3, f"mnist14_paper_s{s}", shape="m14_h784", arm="paper", seed=s, tag="ftd")
        add("mnist14", 3, f"mnist14_rbm_t_s{s}", shape="m14_h784", arm="rbm_t", seed=s, tag="ftd")
    return rows


def row_of(rid):
    for r in plan_rows():
        if r["id"] == rid:
            return r
    raise KeyError(rid)


# ---------------------------------------------------------------------------------------------------------------------
# install / restore: the source driver's install, then every experiments.* module ROOT equal to the source's root moved to the group's subroot
# ---------------------------------------------------------------------------------------------------------------------
_ORIG = {}


def group_root(group):
    return ROOT / group


def install(group):
    if _ORIG:
        if _ORIG["group"] == group:
            return _ORIG["mod"]
        restore()
    g = GROUPS[group]
    mod = importlib.import_module(g["module"])
    mod.install()
    src = results_dir(g["source"]); dst = group_root(group); dst.mkdir(parents=True, exist_ok=True)
    moved = []
    for name, m in list(sys.modules.items()):
        if not name.startswith("experiments.") or m is None:
            continue
        for attr in ("ROOT",):
            v = getattr(m, attr, None)
            if isinstance(v, Path) and v.resolve() == src.resolve():
                moved.append((m, attr, v)); setattr(m, attr, dst)
        v = getattr(m, "COORD", None)
        if isinstance(v, Path) and v.name.startswith("clln_edges_") and v != COORD:
            moved.append((m, "COORD", v)); setattr(m, "COORD", COORD)
    if g["kind"] == "S3_long":
        for k, (exp, rid) in LONG_NEW.items():
            mod.LONG_ROWS[k] = (results_dir(exp), rid)
    _ORIG.update(group=group, mod=mod, moved=moved)
    return mod


def restore():
    if not _ORIG:
        return
    for m, attr, v in reversed(_ORIG["moved"]):
        setattr(m, attr, v)
    mod = _ORIG["mod"]
    if GROUPS[_ORIG["group"]]["kind"] == "S3_long":
        for k in LONG_NEW:
            mod.LONG_ROWS.pop(k, None)
    mod.restore()
    _ORIG.clear()


# ---------------------------------------------------------------------------------------------------------------------
# setup: the source's schedule, rates and data report copied under each subroot (the data .npz regenerated by the source's generator)
# ---------------------------------------------------------------------------------------------------------------------
COPY = ["pilots/schedule.json", "rates.json", "data/data_report.json"]


def cmd_setup(a):
    rec = {}
    for group, g in GROUPS.items():
        src = results_dir(g["source"]); dst = group_root(group); dst.mkdir(parents=True, exist_ok=True)
        rec[group] = []
        for rel in COPY:
            if (src / rel).exists() and not (dst / rel).exists():
                (dst / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src / rel, dst / rel); rec[group].append(rel)
        jdump(dict(source=f"results/{g['source']}", copied=COPY, at=utcnow()), dst / "source.json")
    print(json.dumps(rec))


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def ns(**kw):
    base = dict(steps=None, every=None, fresh=False, tag="", no_wait=True, offsets=None, sweeps=None, suffix="")
    base.update(kw); return argparse.Namespace(**base)


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    r = row_of(a.row); g = GROUPS[r["group"]]
    mod = install(r["group"])
    print(f"[reseed] {utcnow()} row {r['id']} group {r['group']} root {group_root(r['group'])}", flush=True)
    try:
        if g["kind"] == "O_run":
            from experiments import e4_rkm_offdiag as O
            O.cmd_run(ns(shape=r["shape"], arm=r["arm"], seed=r["seed"], tag=r["tag"]))
        elif g["kind"] == "DS_run":
            mod.cmd_run(ns(shape=r["shape"], arm=r["arm"], seed=r["seed"], tag=r["tag"]))
        elif g["kind"] == "R_run":
            mod.cmd_run(ns(shape=r["shape"], arm=r["arm"], seed=r["seed"], tag=r["tag"]))
        elif g["kind"] == "S3_run":
            mod.cmd_run(ns(shape=r["shape"], arm=r["arm"], seed=r["seed"], tag=r["tag"]))
        elif g["kind"] == "S3_long":
            src_root, rid = mod.LONG_ROWS[r["row"]]; lg = Path(src_root) / "runs" / rid / "log.txt"
            t0 = time.time()
            while not (lg.exists() and "done" in lg.read_text()) and time.time() - t0 < 14 * 3600:      # a source row of this task still running
                time.sleep(120)
            mod.cmd_longchain(ns(row=r["row"]))
    finally:
        restore()
    print(f"[reseed] {utcnow()} done {r['id']}", flush=True)


def claim_dir():
    return ROOT / "claims"


def cmd_lane(a):
    """One lane on one core: claim the next unclaimed row of the plan (mkdir lock) and run it as a child under taskset with one thread, until
    the plan is empty; one line per row start and end in logs/lane_<core>.log."""
    claim_dir().mkdir(parents=True, exist_ok=True); (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    lg = ROOT / "logs" / f"lane_{a.core}.log"
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="", PYTHONUNBUFFERED="1")
    while True:
        mine = None
        for r in plan_rows():
            try:
                (claim_dir() / r["id"]).mkdir()
            except FileExistsError:
                continue
            mine = r; break
        if mine is None:
            with open(lg, "a") as f:
                f.write(f"{utcnow()} lane {a.core} queue empty\n")
            return
        (claim_dir() / mine["id"] / "lane").write_text(f"{a.core} {os.getpid()} {utcnow()}\n")
        with open(lg, "a") as f:
            f.write(f"{utcnow()} start {mine['id']}\n")
        out = open(ROOT / "logs" / f"row_{mine['id']}.log", "a")
        t0 = time.time()
        p = subprocess.run(["taskset", "-c", str(a.core), PY, str(Path(__file__).resolve()), "run", "--row", mine["id"]], cwd=str(REPO), env=env, stdout=out,
                           stderr=subprocess.STDOUT)
        out.close()
        with open(lg, "a") as f:
            f.write(f"{utcnow()} end {mine['id']} rc {p.returncode} {(time.time() - t0) / 3600:.2f} h\n")
        (claim_dir() / mine["id"] / ("done" if p.returncode == 0 else f"rc{p.returncode}")).write_text(utcnow() + "\n")


def cmd_queue(a):
    for r in plan_rows():
        c = claim_dir() / r["id"]
        st = "done" if (c / "done").exists() else ("failed" if any(c.glob("rc*")) else ("running" if c.exists() else "queued"))
        print(f"{r['item']} {r['id']:36s} {st}")


# ---------------------------------------------------------------------------------------------------------------------
# bench: one row per group, a few updates and one chi checkpoint on one thread (the long-chain group: 30 sweeps of the chain)
# ---------------------------------------------------------------------------------------------------------------------
def cmd_bench(a):
    import torch
    torch.set_num_threads(1)
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for group in a.groups:
        rep = next(r for r in plan_rows() if r["group"] == group and (a.arm is None or r.get("arm") == a.arm))
        g = GROUPS[group]; mod = install(group)
        t = time.time()
        try:
            if g["kind"] == "S3_long":
                src_root, rid = mod.LONG_ROWS[rep["row"]]
                r, cfg = mod.replay_run(Path(src_root) / "runs" / rid, tag="bench")
                t_init = time.time() - t
                tt = time.time()
                for _ in range(a.n_upd):
                    r.update()
                t_upd = (time.time() - tt) / a.n_upd
                from clln_edges import rkm
                W = r.model.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W)
                tt = time.time(); mod.chain_series(r, U[:, :1], Vt.T[:, :1], 30); t_sweep = (time.time() - tt) / 30
                row = dict(row=rep["id"], t_init_s=t_init, t_update_s=t_upd, t_sweep_s=t_sweep, est_checkpoint_3000_s=3000 * t_sweep,
                           est_row_h=(len(mod.LONG_OFFSETS) * 3000 * t_sweep + cfg["steps"] * 0.6 * t_upd) / 3600)
            else:
                if g["kind"] == "O_run":
                    from experiments import e4_rkm_offdiag as O
                    mk = lambda st: O.make_run(rep["shape"], rep["arm"], 0, steps=st, tag="bench", every=10 ** 9)
                    sched_steps = O.run_setting(*O.shape_of(rep["shape"]), rep["arm"], tag=rep["tag"])
                elif g["kind"] == "DS_run":
                    mk = lambda st: mod.make_run(rep["shape"], rep["arm"], 0, steps=st, tag="bench")
                    sched_steps = mod.run_setting(*mod.shape_of(rep["shape"]), rep["shape"], rep["arm"])
                else:
                    mk = lambda st: mod.make_run(rep["shape"], rep["arm"], 0, steps=st, tag="bench", every=10 ** 9)
                    from experiments import e4_rkm_offdiag as O
                    sched_steps = O.run_setting(*O.shape_of(rep["shape"]), rep["arm"], tag=rep["tag"]) if g["kind"] == "S3_run" else None
                    if sched_steps is None:
                        from experiments import e4_fss_mnist28_pair as P
                        sched_steps = P.run_setting(*mod.shape_of(rep["shape"]), rep["arm"], tag=rep["tag"])
                r = mk(100); t_init = time.time() - t
                r.t0 = time.time()
                tt = time.time()
                for _ in range(a.n_upd):
                    r.update()
                t_upd = (time.time() - tt) / a.n_upd
                tt = time.time(); r.checkpoint(0); t_ckpt = time.time() - tt
                S = sched_steps; sch = [tuple(x) for x in S["chi_schedule"]]; steps = int(S["steps"])
                n_chi = sum(1 for st in range(0, steps + 1) if r.chi_due(st)) if hasattr(r, "chi_due") else None
                row = dict(row=rep["id"], t_init_s=t_init, t_update_s=t_upd, t_chi_checkpoint_s=t_ckpt, steps=steps, n_chi=n_chi, chi_schedule=sch,
                           est_row_h=(steps * t_upd + (n_chi or 0) * t_ckpt) / 3600)
                shutil.rmtree(r.dir, ignore_errors=True)
        finally:
            restore()
        row.update(load=float(open("/proc/loadavg").read().split()[0]), core=a.core, at=utcnow(), rss_gb=_rss_gb())
        out[group if a.arm is None else f"{group}_{a.arm}"] = row
        print(group, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "chi_schedule"}), flush=True)
        jdump(out, ROOT / "bench.json")


def _rss_gb():
    try:
        for line in open("/proc/self/status"):
            if line.startswith("VmHWM"):
                return int(line.split()[1]) / 1e6
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------------------------------------------------
# declaration: per claim the landed value, its file, the landed band (the source report's own "what would overturn" threshold) and the
# prediction, written before any row
# ---------------------------------------------------------------------------------------------------------------------
CLAIMS = {
    "C1_swap2000_full": dict(item=1, group="swap2000", part="BD", file="results/e4_fss_n4000/first_transition.json (ratio); report section 4.1",
                             claim="circuit full visible swap ratio (4000, 1000) / (1000, 4000) at N 2000", landed=1.86, landed_range=[1.77, 1.95], n_landed=3,
                             band=[1.5, None], band_rule="overturned if the (4000, 1000) gmean falls under 40 or the (1000, 4000) gmean rises over 33 (the ratio under 1.5): report section 6",
                             prediction="inside 1.6 to 2.1 at five realizations, the log standard error from 0.048 to about 0.04 (the spread itself is the (4000, 1000) cell's; one more high draw like seed 2's 54.3 would keep it)"),
    "C1_swap2000_conn": dict(item=1, group="swap2000", part="BD", file="results/e4_fss_n4000/first_transition.json (ratio, connected visible)", claim="circuit connected visible swap ratio at N 2000",
                             landed=2.05, landed_range=[2.01, 2.09], n_landed=3, band=[1.85, 2.25], band_rule="the smaller layer's within-well peak reading 10 percent off on new draws (section 6)",
                             prediction="inside 2.0 to 2.1, log se about 0.015"),
    "C1_swap2000_rbm": dict(item=1, group="swap2000", part="BD", file="results/e4_fss_n4000/first_transition.json (rbm_pcd ratio)", claim="plain RBM full visible swap ratio at N 2000",
                            landed=1.31, landed_range=[1.27, 1.36], n_landed=3, band=[1.2, 1.5], band_rule="the scale-free split statement (section 6)", prediction="inside 1.25 to 1.40"),
    "C2_heat2000_ke": dict(item=2, group="heat2000", part="BE", file="results/e4_rkm_dissip_size/analysis.json part1 groups; tables.md Part 1 d",
                           claim="heat law coefficient k_e (secant at e_tot 0.2) at N 2000 on (1000, 4000) and (4000, 1000), circuit", landed="1.59 to 1.65 settled from N 2000 (shape means)", n_landed=3,
                           band=[1.5, 1.75], band_rule="the settled value is firm if the five-seed shape means stay inside the landed 1.59 to 1.74 band with a seed sd under 0.05",
                           prediction="five-seed shape means within 0.03 of the three-seed ones; k_f 0.87 to 0.93; kink w_eff 1.076 to 1.090"),
    "C3_mnist14_resid": dict(item=3, group="mnist14", part="AX (Part 2)", file="results/e4_fss_realpanel/analysis.json part2",
                             claim="matched RBM full-peak residual over the circuit at MNIST (196, 784), visible / hidden", landed=[1.060, 1.069], n_landed=5, landed_se_units=[1.7, 1.9],
                             band=[1.0, None], band_rule="the alternative (G): ten seeds moving the ratio inside one standard error of 1 (report section 7)",
                             prediction="at ten seeds the residual stays at 1.04 to 1.08 and its distance from 1 reaches 2.5 to 3 standard errors; the connected ratio within 2 percent of 1"),
    "C4_fashion_conn": dict(item=4, group="fashion", part="AX", file="results/e4_fss_realpanel/analysis.json ratios.fashion, constants",
                            claim="Fashion circuit connected swap ratios visible / hidden and the connected constant", landed=dict(ratio_v=2.063, ratio_h=0.472, constants=[0.256, 0.265, 0.264, 0.250]), n_landed=3,
                            band=dict(ratio_v=[1.7, 2.3], ratio_h=[0.435, 0.575]), band_rule="report section 7", prediction="ratios within 2 percent of the landed ones, constants within 0.01"),
    "C4_fashion_rbm": dict(item=4, group="fashion", part="AX", file="results/e4_fss_realpanel/analysis.json ratios.fashion (rbm_pcd geometric means)",
                           claim="plain RBM geometric mean over the layers across the Fashion swap, connected / full", landed=[1.053, 1.077], n_landed=3, band=[0.87, 1.15],
                           band_rule="report section 7", prediction="connected 1.02 to 1.08, full 1.0 to 1.15; the matched RBM within 1 percent of the circuit on the connected ratios"),
    "C5_long4000": dict(item=5, group="long4000", part="swap3", file="results/e4_fss_swap3/longchain/c4000_ext.json, r4000.json; tables.md Part 2",
                        claim="the 3000-sweep full peak over the 300-sweep one at N 4000 on the diagonal (f), circuit / RBM, and the connected peak within 5 percent", landed=dict(f_circuit=2.000, f_rbm=1.423), n_landed=1,
                        band=dict(f_circuit=[1.3, None], connected=[0.95, 1.05]), band_rule="the swap3 report's section 7: the full chi is the chain's (f grows with N); one realization per machine",
                        prediction="on seed 2: f_circuit 1.4 to 2.3, f_rbm 1.2 to 1.6, the connected peak within 5 percent at every length"),
    "C6_swap4000_conn": dict(item=6, group="swap4000", part="swap3", file="results/e4_fss_swap3/tables.md three-size table; analysis.json n4000",
                             claim="circuit connected visible swap ratio at N 4000", landed=2.101, n_landed=1, band=[1.95, 2.25], band_rule="the swap3 report's section 7",
                             prediction="two realizations per shape: 2.03 to 2.15, the constant 0.24 to 0.27 on every layer"),
    "C6_heat4000": dict(item=6, group="heat4000", part="BE", file="results/e4_rkm_dissip_size/tables.md Part 1 a", claim="the kink at N 4000 (w_eff, kink minus peak) and k_e", n_landed=1,
                        landed=dict(kink_w=[1.08, 1.08], kink_minus_peak=[-0.023, -0.0238]), band=dict(kink_w=[1.07, 1.095]), band_rule="the size-free kink (section 4.4)",
                        prediction="seed 1 kink w_eff 1.075 to 1.09, kink minus peak -0.015 to -0.035"),
    "C6_diag4000_rbm": dict(item=6, group="diag4000", part="BD", file="results/e4_fss_n4000/first_transition.json n4000", claim="plain RBM N 4000 diagonal full-peak gmean",
                            landed=43.0, landed_range=[40.3, 47.4], n_landed=3, band=[39.3, 53.2], band_rule="Part 1's declared 0.85 to 1.15 band of the N^(1/2) law (section 5)",
                            prediction="five-realization gmean 40 to 46, log sd 0.05 to 0.09"),
}


def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.fresh:
        print("declared already"); return
    jdump(dict(declared_at=utcnow(), task="clln-e4-rkm-reseed", claims=CLAIMS, rows=plan_rows(), bench="results/e4_rkm_reseed/bench.json",
               protocol="every row is the landed row's configuration through the landed driver's own run or longchain command (install() of the source, its roots moved to results/e4_rkm_reseed/<group>/), only the seed or the realization changed; the readers are the source drivers' own (first-transition estimator, dissip_size row_reading, swap3 longchain prefixes); the landed and the new draws pooled per cell with the same estimator; a claim's verdict moves if the pooled value leaves its band",
               compute="CPU only, eight single-thread lanes on logical cores 3, 6, 7, 8, 13, 16, 24, 25, CUDA hidden",
               amendments=[]), p)
    print("declared", p)


def cmd_amend(a):
    p = ROOT / "declared.json"; d = jload(p)
    d["amendments"].append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to)); jdump(d, p); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# analysis: the landed draws read by the landed readers first (the reproduction check against the landed numbers), then pooled with the new
# ---------------------------------------------------------------------------------------------------------------------
def astats(vals):
    """Arithmetic statistics of a reading over draws (mean, sd, standard error, range)."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else None, se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else None,
                min=float(v.min()), max=float(v.max()), values=v.tolist())


def ft_rows():
    """Every first-transition realization of the swap and diagonal cells (the landed rows and this task's), tagged by origin, with the
    landed rules: the size-reach scout's N 2000 pilots are realizations (its RBM (1000, 4000) pilot excluded, amendment 3, its seed 0 ft
    re-run in its place); the swap3 scout's pilots are cadence checks; the N 4000 diagonal's seed 0 is Part Q's circuit pilot and RBM pilotd1."""
    from experiments import e4_fss_mnist28_dense as DN
    out = []
    srcs = [(results_dir("e4_fss_n4000"), "n4000"), (results_dir("e4_rkm_offdiag"), "offdiag"), (results_dir("e4_fss_swap3"), "swap3"),
            (group_root("swap2000"), "reseed"), (group_root("swap4000"), "reseed"), (group_root("diag4000"), "reseed")]
    for root, origin in srcs:
        if not (root / "runs").exists():
            continue
        for r in DN.realizations_of(root, origin):
            keep = False
            if origin == "n4000":
                keep = r["id"] != "planted1000_rbm_pcd_nh4000_s0_pilot"
            elif origin == "offdiag":
                keep = r["id"] in ("planted4000_paper_nh4000_s0_pilot", "planted4000_rbm_pcd_nh4000_s0_pilotd1")
            elif origin == "swap3":
                keep = r["tag"] == "ftd"
            else:
                keep = True
            r["source"] = "dense" if keep else "cadence_check"
            out.append(r)
    return out


FT_CELLS = {"swap2000": [("planted1000", 4000), ("planted4000", 1000)], "swap4000": [("planted2000", 8000), ("planted8000", 2000)], "diag4000": [("planted4000", 4000)]}
FT_ARMS = {"swap2000": ("paper", "rbm_pcd"), "swap4000": ("paper", "rbm_t"), "diag4000": ("paper", "rbm_pcd")}


def ft_analysis():
    from experiments import e4_fss_mnist28_dense as DN
    from experiments import e4_fss_mnist28_pair as P
    rows = ft_rows()
    landed = [r for r in rows if r["origin"] != "reseed"]
    T_l, T_p = DN.table_of(landed), DN.table_of(rows)
    out = {}
    for grp, cells in FT_CELLS.items():
        blk = dict(cells={}, ratios={})
        for arm in FT_ARMS[grp]:
            for ds, nh in cells:
                k = f"{ds}_{arm}_nh{nh}"
                for lab, T in (("landed", T_l), ("pooled", T_p)):
                    e = T.get(k)
                    if e:
                        blk["cells"].setdefault(k, {})[lab] = {q: e[q] for q in DN.Q} | dict(n=e["n_resolved"], seeds=[x["seed"] for x in e["realizations"] if not x["under_resolved"]],
                                                                                            n_under_resolved=e["n_under_resolved"], const_v=e.get("chiabs_v_over_sqrt_layer"), const_h=e.get("chiabs_h_over_sqrt_layer"))
            if len(cells) == 2:
                ka, kb = (f"{cells[0][0]}_{arm}_nh{cells[0][1]}", f"{cells[1][0]}_{arm}_nh{cells[1][1]}")
                blk["ratios"][arm] = {lab: P.ratios_of(T, ka, kb, arm) for lab, T in (("landed", T_l), ("pooled", T_p))}
        out[grp] = blk
    return out


def heat_analysis():
    from experiments import e4_rkm_dissip_size as DS
    DS.install()
    try:
        dirs = [(d, "landed") for d in DS.finished_rows(results_dir("e4_rkm_dissip_size"))] + [(d, "reseed") for g in ("heat2000", "heat4000") if (group_root(g) / "runs").exists() for d in DS.finished_rows(group_root(g))]
        recs = []
        for d, origin in dirs:
            r = DS.row_reading(d); r.pop("_series", None); r["origin"] = origin
            if r["arm"] == "paper" and r["N"] >= 2000:
                recs.append(r)
    finally:
        DS.restore()

    def rd(r):
        f = (r.get("fits_dense") or {}).get("sigma") or {}; L = r["law"]
        return dict(k_e_secant_02=(L.get("secant_02") or {}).get("k_e"), k_e_whole_row=L["k_e_whole_row"]["k"], k_f_whole_row=L["k_f_whole_row"]["k"],
                    k_e_full_at_secant_02=(L.get("secant_02") or {}).get("k_e_full"), kink_w=f.get("breakpoint"), kink_minus_peak=f.get("kink_minus_peak"), slope_after_rel=f.get("slope_after_rel"),
                    chi_peak_w=(r.get("first_peak") or {}).get("w"), is_kink=f.get("is_kink"))
    out = {}
    for r in recs:
        out.setdefault(r["shape"], dict(n_v=r["n_v"], nh=r["nh"], N=r["N"], rows=[]))["rows"].append(dict(id=r["id"], seed=r["seed"], origin=r["origin"], **rd(r)))
    for sh, e in out.items():
        for lab, sel in (("landed", lambda x: x["origin"] == "landed"), ("pooled", lambda x: True)):
            rs = [x for x in e["rows"] if sel(x)]
            e[lab] = {q: astats([x[q] for x in rs]) for q in ("k_e_secant_02", "k_e_whole_row", "k_f_whole_row", "k_e_full_at_secant_02", "kink_w", "kink_minus_peak", "slope_after_rel", "chi_peak_w")}
            e[lab]["n_kink"] = sum(1 for x in rs if x["is_kink"])
    return out


def panel_analysis():
    """The real-data panel (the realpanel scout's gather on the landed roots plus this task's rows, its residual and ratio readers)."""
    from experiments import e4_fss_mnist28_dense as DN
    from experiments import e4_fss_realpanel as R
    rows, _ = R.gather()
    for g in ("mnist14", "fashion"):
        if (group_root(g) / "runs").exists():
            for r in DN.realizations_of(group_root(g), "reseed"):
                r["source"] = "dense" if r["tag"] == "ftd" else "cadence_check"; rows.append(r)
    landed = [r for r in rows if r["origin"] != "reseed"]
    out = {}
    for lab, rs in (("landed", landed), ("pooled", rows)):
        T = DN.table_of(rs)
        blk = dict(ratios=R.three_pair_ratios(T, pairs={"fashion": R.PAIRS["fashion"]}), residual={})
        for shape in ("m14_h784", "f14_h784", "f28_h196"):
            ds, nh = R.MEMBERS[shape]
            et, ec = T.get(f"{ds}_rbm_t_nh{nh}"), T.get(f"{ds}_paper_nh{nh}")
            if et and ec:
                blk["residual"][shape] = R.residual_of(et, ec)
        blk["cells"] = {k: dict(n=e["n_resolved"], seeds=sorted(x["seed"] for x in e["realizations"] if not x["under_resolved"]), n_under_resolved=e["n_under_resolved"],
                                const_v=e.get("chiabs_v_over_sqrt_layer"), const_h=e.get("chiabs_h_over_sqrt_layer"), **{q: e[q] for q in DN.Q})
                        for k, e in T.items() if e["dataset"] in ("mnist14", "fashion14", "fashion28")}
        out[lab] = blk
    return out


def long_reading(paths, declared_only=False):
    """The f factor (the 3000-sweep full peak over the 300-sweep one, maxima over the checkpoints through the top) and the connected change, per
    layer; `paths` one record or a record and its extension (the swap3 scout's c4000 and c4000_ext); `declared_only` keeps the five checkpoints
    -2 to +2 around the peak (the swap3 declaration's reading; the extended one is -2 to +6)."""
    rd = {}; pk = None
    for path in ([paths] if isinstance(paths, (str, Path)) else paths):
        rec = jload(path); rd.update(rec["readings"]); pk = rec["step_at_peak"]; n_v, nh = rec["n_v"], rec["nh"]
    if not rd:
        return None
    steps = sorted(int(k) for k in rd)
    if declared_only:
        i = steps.index(pk) if pk in steps else min(range(len(steps)), key=lambda j: abs(steps[j] - pk))
        steps = steps[max(0, i - 2): i + 3]
    rd = {str(k): rd[str(k)] for k in steps}
    out = dict(sources=[str(p) for p in ([paths] if isinstance(paths, (str, Path)) else paths)], step_at_peak=pk, targets=steps, declared_only=declared_only, n_v=n_v, nh=nh,
               note="full and connected are the records' per-layer values (chi = N_layer var(m) in the estimator's normalization over N_layer); N_layer chi is the value times N_layer")
    for layer in ("v", "h"):
        mx = {n: max(r["prefixes"][n][layer]["chi"] for r in rd.values()) for n in ("300", "1000", "3000")}
        cx = {n: max(r["prefixes"][n][layer]["chiabs"] for r in rd.values()) for n in ("300", "1000", "3000")}
        at = max(rd.values(), key=lambda r: r["prefixes"]["3000"][layer]["chi"])
        out[layer] = dict(full=mx, connected=cx, f=mx["3000"] / mx["300"], f_1000=mx["1000"] / mx["300"], connected_change=cx["3000"] / cx["300"] - 1,
                          step_of_3000_peak=at["step"], two_state_frac_3000_at_peak=at["prefixes"]["3000"][layer]["two_state"] / at["prefixes"]["3000"][layer]["chi"], hops_3000_at_peak=at["prefixes"]["3000"][layer]["hops_per_chain"],
                          occupancy_3000_at_peak=at["prefixes"]["3000"][layer]["occupancy"], tau_3000_at_peak=at["prefixes"]["3000"][layer]["tau"])
    out["identity"] = dict(max_rel_sv1=max(r["check"]["rel_sv1"] for r in rd.values()), max_rel_chi300=max(r["check"]["rel_chi300"] for r in rd.values()))
    return out


def long_analysis():
    s3 = results_dir("e4_fss_swap3") / "longchain"
    out = dict(landed=dict(c4000s1=dict(extended=long_reading([s3 / "c4000.json", s3 / "c4000_ext.json"]), declared=long_reading(s3 / "c4000.json", True)),
                           r4000s1=dict(extended=long_reading(s3 / "r4000.json"), declared=long_reading(s3 / "r4000.json", True))), reseed={})
    for k in LONG_NEW:
        for g in ("long4000", "long2000"):
            p = group_root(g) / "longchain" / f"{k}.json"
            if p.exists():
                out["reseed"][k] = dict(extended=long_reading(p), declared=long_reading(p, True))
    # the N 2000 swap pair on the long chain: seed 1 (the swap3 scout's c2000s, e2000) and seed 2 (amendment 1); large N_v over small N_v
    sw = {}
    for lab, (pa, pb) in dict(s1=(s3 / "c2000s.json", s3 / "e2000.json"), s2=(group_root("long2000") / "longchain" / "c2000s_s2.json", group_root("long2000") / "longchain" / "e2000_s2.json")).items():
        if pa.exists() and pb.exists():
            ra, rb = long_reading(pa), long_reading(pb)
            fv, fh = rb["n_v"] / ra["n_v"], rb["nh"] / ra["nh"]
            sw[lab] = {n: dict(full_visible=fv * rb["v"]["full"][n] / ra["v"]["full"][n], full_hidden=fh * rb["h"]["full"][n] / ra["h"]["full"][n],
                               connected_visible=fv * rb["v"]["connected"][n] / ra["v"]["connected"][n], connected_hidden=fh * rb["h"]["connected"][n] / ra["h"]["connected"][n]) for n in ("300", "1000", "3000")}
            sw[lab]["log_change_full_visible_300_to_3000"] = math.log(sw[lab]["3000"]["full_visible"] / sw[lab]["300"]["full_visible"])
            sw[lab]["log_change_connected_visible_300_to_3000"] = math.log(sw[lab]["3000"]["connected_visible"] / sw[lab]["300"]["connected_visible"])
    out["swap_n2000"] = sw
    sw4 = {}
    for lab, (pa, pb) in dict(s0=(s3 / "f4000.json", s3 / "g4000.json"), s1=(group_root("long4000") / "longchain" / "f4000_s1.json", group_root("long4000") / "longchain" / "g4000_s1.json")).items():
        if pa.exists() and pb.exists():
            ra, rb = long_reading(pa), long_reading(pb)
            fv, fh = rb["n_v"] / ra["n_v"], rb["nh"] / ra["nh"]
            sw4[lab] = {n: dict(full_visible=fv * rb["v"]["full"][n] / ra["v"]["full"][n], full_hidden=fh * rb["h"]["full"][n] / ra["h"]["full"][n],
                               connected_visible=fv * rb["v"]["connected"][n] / ra["v"]["connected"][n], connected_hidden=fh * rb["h"]["connected"][n] / ra["h"]["connected"][n]) for n in ("300", "1000", "3000")}
            sw4[lab]["log_change_full_visible_300_to_3000"] = math.log(sw4[lab]["3000"]["full_visible"] / sw4[lab]["300"]["full_visible"])
            sw4[lab]["log_change_connected_visible_300_to_3000"] = math.log(sw4[lab]["3000"]["connected_visible"] / sw4[lab]["300"]["connected_visible"])
    out["swap_n4000"] = sw4
    return out


# ---------------------------------------------------------------------------------------------------------------------
# tables: per claim the landed reading (reproduced by the landed reader), the pooled reading, the error bar's change, the verdict
# ---------------------------------------------------------------------------------------------------------------------
def _r(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def ratio_line(lab, rr, q):
    x = (rr or {}).get("ratios", {}).get(q) if q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h") else (rr or {}).get("geometric_mean", {}).get(q)
    if not x:
        return f"{lab} n/a"
    return f"{x['ratio']:.3f} (log se {_r(x.get('log_se'))}; 16 to 84 {x['ratio_16_84'][0]:.3f} to {x['ratio_16_84'][1]:.3f})"


def write_tables(an):
    L = ["# Reseed tables (`results/e4_rkm_reseed/analysis.json`, written by `experiments/e4_rkm_reseed.py analyze`)", ""]
    ft = an.get("first_transition", {})
    L += ["## First-transition swap ratios (large N_v over small N_v; the Bachtis estimator; geometric means over realizations)", "",
          "| group | machine | quantity | landed (n per shape) | pooled (n per shape) | log se landed / pooled |", "|---|---|---|---|---|---|"]
    for grp in ("swap2000", "swap4000"):
        for arm, rr in ft.get(grp, {}).get("ratios", {}).items():
            for q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h", "full", "connected"):
                a_, b_ = rr["landed"], rr["pooled"]
                xl = (a_ or {}).get("ratios", {}).get(q) or (a_ or {}).get("geometric_mean", {}).get(q)
                xp = (b_ or {}).get("ratios", {}).get(q) or (b_ or {}).get("geometric_mean", {}).get(q)
                if not xl and not xp:
                    continue
                cl = ft[grp]["cells"]; nl = "/".join(str(cl[k]["landed"]["n"]) for k in (a_["a"], a_["b"])) if a_ else "n/a"
                npool = "/".join(str(cl[k]["pooled"]["n"]) for k in (b_["a"], b_["b"])) if b_ else "n/a"
                L.append(f"| {grp} | {arm} | {q} | {_r(xl['ratio']) if xl else 'n/a'} ({nl}) | {_r(xp['ratio']) if xp else 'n/a'} ({npool}) | {_r((xl or {}).get('log_se'))} / {_r((xp or {}).get('log_se'))} |")
    L += ["", "## First-transition cells (per realization: the full visible peak N_v chi and the connected peaks over sqrt(N_layer))", "",
          "| cell | set | n | seeds | full visible gmean (log sd) | values | connected v / h constant |", "|---|---|---|---|---|---|---|"]
    for grp, b in ft.items():
        for k, c in b["cells"].items():
            for lab in ("landed", "pooled"):
                e = c.get(lab)
                if e and e.get("chi_v"):
                    L.append(f"| {k} | {lab} | {e['n']} | {e['seeds']} | {e['chi_v']['gmean']:.2f} ({_r(e['chi_v']['log_sd'])}) | {', '.join(f'{v:.1f}' for v in e['chi_v']['values'])} | {_r(e['const_v'])} / {_r(e['const_h'])} |")
    he = an.get("heat", {})
    L += ["", "## The heat law and the kink (circuit rows; arithmetic mean, sd, standard error over seeds)", "",
          "| shape | N | set | n | k_e secant 0.2 | k_e whole row | k_f whole row | kink w_eff | kink minus peak | after-slope | kinks |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    fm = lambda x: "n/a" if not x else (f"{x['mean']:.4f}" + (f" (sd {x['sd']:.4f}, se {x['se']:.4f})" if x.get("sd") is not None else ""))
    for sh, e in sorted(he.items()):
        for lab in ("landed", "pooled"):
            g = e[lab]
            L.append(f"| {sh} ({e['n_v']}, {e['nh']}) | {int(e['N'])} | {lab} | {g['k_e_secant_02']['n'] if g['k_e_secant_02'] else 0} | {fm(g['k_e_secant_02'])} | {fm(g['k_e_whole_row'])} | {fm(g['k_f_whole_row'])} | {fm(g['kink_w'])} | {fm(g['kink_minus_peak'])} | {fm(g['slope_after_rel'])} | {g['n_kink']} |")
    pa = an.get("panel", {})
    L += ["", "## The real-data panel: the matched RBM over the circuit per member (geometric means; sigmas from 1)", "",
          "| member | set | n (rbm_t / circuit) | full visible | full hidden | connected visible | connected hidden |", "|---|---|---|---|---|---|---|"]
    for lab in ("landed", "pooled"):
        for sh, r in (pa.get(lab, {}).get("residual") or {}).items():
            cell = lambda q: f"{r[q]['ratio']:.3f} ({r[q]['sigmas_from_one']:+.2f} se)" if r.get(q) and r[q].get("sigmas_from_one") is not None else "n/a"
            L.append(f"| {sh} | {lab} | {r['chi_v']['n_rbm_t']} / {r['chi_v']['n_circuit']} | {cell('chi_v')} | {cell('chi_h')} | {cell('chiabs_v')} | {cell('chiabs_h')} |")
    L += ["", "## The Fashion pair (f28_h196 over f14_h784): swap ratios and the geometric mean over the layers", "",
          "| machine | quantity | landed | pooled |", "|---|---|---|---|"]
    for arm in ("paper", "rbm_t", "rbm_pcd"):
        for q in ("chiabs_v", "chiabs_h", "chi_v", "chi_h", "connected", "full"):
            L.append(f"| {arm} | {q} | {ratio_line('landed', pa.get('landed', {}).get('ratios', {}).get('fashion', {}).get(arm), q)} | {ratio_line('pooled', pa.get('pooled', {}).get('ratios', {}).get('fashion', {}).get(arm), q)} |")
    L += ["", "| cell | set | n | seeds | connected v / h constant |", "|---|---|---|---|---|"]
    for lab in ("landed", "pooled"):
        for k, c in sorted((pa.get(lab, {}).get("cells") or {}).items()):
            L.append(f"| {k} | {lab} | {c['n']} | {c['seeds']} | {_r(c['const_v'])} / {_r(c['const_h'])} |")
    lo = an.get("long", {})
    L += ["", "## The long chain at N 4000 (f = 3000-sweep full peak over 300-sweep, maxima over the checkpoints through the top)", "",
          "| row | reading | targets | f visible | f at 1000 | connected change | two-state share of the 3000-sweep peak | hops per chain | identity sv1 / chi300 |", "|---|---|---|---|---|---|---|---|---|"]
    for grp in ("landed", "reseed"):
        for k, v in lo.get(grp, {}).items():
            for m, x in v.items():
                if x:
                    L.append(f"| {k} ({grp}) | {m} | {x['targets'][0]} to {x['targets'][-1]} | {x['v']['f']:.3f} | {x['v']['f_1000']:.3f} | {x['v']['connected_change']:+.3f} | {x['v']['two_state_frac_3000_at_peak']:.2f} | {x['v']['hops_3000_at_peak']:.2f} | {x['identity']['max_rel_sv1']:.1e} / {x['identity']['max_rel_chi300']:.1e} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("wrote", ROOT / "tables.md")


def cmd_figures(a):
    """figures/reseed_claims.png: per claim the landed reading against the pooled one with their one-standard-error bars (log scale for the
    ratios); figures/reseed_draws.png: every draw of the first-transition cells and the heat coefficients, landed and new."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = jload(ROOT / "analysis.json"); (ROOT / "figures").mkdir(exist_ok=True)
    items = []
    ft = an["first_transition"]
    for grp, arm, q, lab in (("swap2000", "paper", "chi_v", "N 2000 circuit full"), ("swap2000", "paper", "chiabs_v", "N 2000 circuit connected"),
                             ("swap2000", "rbm_pcd", "chi_v", "N 2000 RBM full"), ("swap4000", "paper", "chi_v", "N 4000 circuit full"), ("swap4000", "paper", "chiabs_v", "N 4000 circuit connected"),
                             ("swap4000", "rbm_t", "chi_v", "N 4000 matched RBM full")):
        rr = ft[grp]["ratios"][arm]
        items.append((lab + " swap ratio", rr["landed"]["ratios"][q], rr["pooled"]["ratios"][q]))
    pa = an["panel"]
    for q, lab in (("chi_v", "MNIST (196, 784) matched over circuit, full v"), ("chi_h", "MNIST (196, 784) matched over circuit, full h")):
        items.append((lab, pa["landed"]["residual"]["m14_h784"][q], pa["pooled"]["residual"]["m14_h784"][q]))
    for arm, q, lab in (("paper", "chiabs_v", "Fashion circuit connected v ratio"), ("rbm_pcd", "connected", "Fashion plain RBM connected gmean"), ("rbm_pcd", "full", "Fashion plain RBM full gmean")):
        g = lambda lab_: (pa[lab_]["ratios"]["fashion"][arm]["ratios"].get(q) or pa[lab_]["ratios"]["fashion"][arm]["geometric_mean"].get(q))
        items.append((lab, g("landed"), g("pooled")))
    fig, ax = plt.subplots(figsize=(8.5, 0.45 * len(items) + 1.2))
    for i, (lab, xl, xp) in enumerate(items):
        for x, dy, col, name in ((xl, 0.15, "0.55", "landed"), (xp, -0.15, "C0", "pooled")):
            if not x:
                continue
            se = x.get("log_se") or 0.0; r = x["ratio"]
            ax.errorbar([r], [i + dy], xerr=[[r - r * math.exp(-se)], [r * math.exp(se) - r]], fmt="o", color=col, ms=4, capsize=2, label=name if i == 0 else None)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([x[0] for x in items], fontsize=8); ax.set_xscale("log"); ax.invert_yaxis()
    ax.set_xlabel("ratio (one log standard error)"); ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3, which="both")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "reseed_claims.png", dpi=130); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    k = 0
    for grp in ("swap2000", "swap4000", "diag4000"):
        for cell, c in ft[grp]["cells"].items():
            if grp == "diag4000" and "nh4000" not in cell:
                continue
            e = c["pooled"]; nl = c["landed"]["n"]
            vals = e["chi_v"]["values"]
            axs[0].scatter([k] * len(vals[:nl]), vals[:nl], c="0.55", s=14); axs[0].scatter([k] * len(vals[nl:]), vals[nl:], c="C0", s=14); k += 1
    axs[0].set_title("first-transition full visible peak per draw\n(grey landed, blue new; one column per cell)", fontsize=9); axs[0].set_yscale("log")
    he = an["heat"]
    for j, (sh, e) in enumerate(sorted(he.items())):
        for r in e["rows"]:
            axs[1].scatter(j, r["k_e_secant_02"], c="0.55" if r["origin"] == "landed" else "C0", s=14)
            axs[2].scatter(j, r["kink_w"], c="0.55" if r["origin"] == "landed" else "C0", s=14)
    for ax_, t in ((axs[1], "heat-law k_e (secant at e_tot 0.2)"), (axs[2], "kink w_eff")):
        ax_.set_xticks(range(len(he))); ax_.set_xticklabels(sorted(he), fontsize=8); ax_.set_title(t, fontsize=9); ax_.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "reseed_draws.png", dpi=130); plt.close(fig)
    print("wrote figures")


def derived(res):
    """The secondary readings the report quotes, each from the analysis above and the landed files it names: the size trend of the circuit's swap
    ratios (weighted fit of the log ratio in log2 N over N 1000, 2000, 4000; N 1000 from the swap3 scout's three-size table, the landed N 4000 log se
    the swap3 scout's pooled-spread value where one realization per shape gave none), the matched RBM's residual at MNIST (196, 784) by seed count,
    the kink-minus-peak exponent over the landed N 1000 rows and every N 2000 and N 4000 row, the N 4000 diagonal's last-octave slopes, and the long
    chain's corrected last-octave slope."""
    out = {}
    ft = res["first_transition"]
    n1000 = dict(chi_v=(1.643, 0.046), chiabs_v=(2.062, 0.013), chi_h=(0.385, None), chiabs_h=(0.480, None))     # results/e4_fss_swap3/tables.md three-size table
    pooled_se_4000 = dict(chi_v=0.092, chiabs_v=0.027)                                                             # results/e4_fss_swap3/declared.json (pooled spread)
    tr = {}
    for q in ("chi_v", "chiabs_v"):
        for lab in ("landed", "pooled"):
            r2 = ft["swap2000"]["ratios"]["paper"][lab]["ratios"][q]; r4 = ft["swap4000"]["ratios"]["paper"][lab]["ratios"][q]
            se4 = r4["log_se"] or pooled_se_4000[q]
            x = np.log2([1000.0, 2000.0, 4000.0]); y = np.log([n1000[q][0], r2["ratio"], r4["ratio"]]); w = 1.0 / np.array([n1000[q][1], r2["log_se"], se4]) ** 2
            X = np.vstack([np.ones(3), x]).T; cov = np.linalg.inv(X.T @ (w[:, None] * X)); b = cov @ X.T @ (w * y)
            tr[f"{q}_{lab}"] = dict(ratios=[n1000[q][0], r2["ratio"], r4["ratio"]], log_se=[n1000[q][1], r2["log_se"], se4], slope_per_octave=float(b[1]), slope_se=float(math.sqrt(cov[1, 1])),
                                    n4000_log_se_source="measured" if r4["log_se"] else "the swap3 scout's pooled spread")
    out["swap_ratio_trend"] = tr
    # the matched residual at MNIST (196, 784) by seed count (the realpanel scout's residual_of on seed subsets)
    from experiments import e4_fss_mnist28_dense as DN
    from experiments import e4_fss_realpanel as R
    rows, _ = R.gather()
    rows += [dict(r, source="dense" if r["tag"] == "ftd" else "cadence_check") for r in DN.realizations_of(group_root("mnist14"), "reseed")] if (group_root("mnist14") / "runs").exists() else []
    lad = {}
    for nmax in (5, 10, 20):
        rs = [r for r in rows if r["dataset"] == "mnist14" and r["nh"] == 784 and r["seed"] < nmax]
        T = DN.table_of(rs); et, ec = T.get("mnist14_rbm_t_nh784"), T.get("mnist14_paper_nh784")
        if et and ec and et["n_resolved"] == nmax and ec["n_resolved"] == nmax:
            lad[str(nmax)] = {q: dict(ratio=x["ratio"], log_se=x["log_se"], sigmas_from_one=x["sigmas_from_one"]) for q, x in R.residual_of(et, ec).items()}
    out["mnist14_residual_by_seeds"] = lad
    # the kink-minus-peak exponent (one exponent, one intercept per direction; the dissipation size-reach scout's pooled_power_fit rule)
    pts = []
    for f in sorted((results_dir("e4_rkm_dissip_size") / "rows").glob("*.json")):
        r = jload(f)
        if r["arm"] == "paper" and r["N"] == 1000 and (r.get("fits_dense") or {}).get("sigma"):
            pts.append(("a" if r["nh"] > r["n_v"] else "b", 1000.0, abs(r["fits_dense"]["sigma"]["kink_minus_peak"]), "landed"))
    for sh, e in res["heat"].items():
        for r in e["rows"]:
            if r["kink_minus_peak"] is not None:
                pts.append((sh.split("_")[1], e["N"], abs(r["kink_minus_peak"]), r["origin"]))

    def pfit(P):
        ds = sorted({p[0] for p in P}); X = np.array([[1.0 if p[0] == d else 0.0 for d in ds] + [math.log(p[1])] for p in P]); y = np.log([p[2] for p in P])
        b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b; s2 = float(r @ r) / (len(y) - X.shape[1]); cov = s2 * np.linalg.inv(X.T @ X)
        return dict(exponent=float(b[-1]), se=float(math.sqrt(cov[-1, -1])), n=len(y))
    out["kink_minus_peak_exponent"] = dict(landed=pfit([p for p in pts if p[3] == "landed"]), pooled=pfit(pts))
    # the N 4000 diagonal: the last-octave slopes from the N 2000 ladder (results/e4_fss_n4000/connected_ladder.json)
    cl = jload(results_dir("e4_fss_n4000") / "connected_ladder.json"); dg = {}
    for arm in ("paper", "rbm_pcd"):
        L2 = cl[arm]["ladder"]["2000"]; c = ft["diag4000"]["cells"][f"planted4000_{arm}_nh4000"]
        for lab in ("landed", "pooled"):
            v4 = np.log(c[lab]["chiabs_v"]["values"]); v2 = np.log(L2["chiabs_v"])
            f4 = c[lab]["chi_v"]
            dg[f"{arm}_{lab}"] = dict(n=c[lab]["n"], full_gmean=f4["gmean"], full_log_sd=f4["log_sd"], connected_gmean=float(np.exp(v4.mean())), connected_log_sd=float(v4.std(ddof=1)),
                                      connected_slope_2000_4000=float((v4.mean() - v2.mean()) / math.log(2)), connected_slope_se=float(math.sqrt(v4.var(ddof=1) / v4.size + v2.var(ddof=1) / v2.size) / math.log(2)),
                                      full_slope_2000_4000=float(math.log(f4["gmean"] / L2["chi_gmean"]) / math.log(2)))
    out["diag4000"] = dg
    # the long chain's corrected last-octave slope (the swap3 scout's rule: the landed 300-sweep slope plus log2(f4000 / f2000); f2000 its seed 1)
    lo = res["long"]; s3a = jload(results_dir("e4_fss_swap3") / "analysis.json")["part2"]
    base_slope = dict(paper=0.411, rbm_pcd=0.396)                     # results/e4_fss_n4000/first_transition.json n4000 slope_2000_to_4000
    f2000 = {"paper": {}, "rbm_pcd": {}}
    for arm, key in (("paper", "c2000"), ("rbm_pcd", "r2000")):
        rec2 = results_dir("e4_fss_swap3") / "longchain" / f"{key}.json"
        f2000[arm] = dict(extended=long_reading(rec2)["v"]["f"], declared=long_reading(rec2, True)["v"]["f"])
    cs = {}
    for arm, s1, s2 in (("paper", lo["landed"]["c4000s1"], lo["reseed"].get("c4000s2")), ("rbm_pcd", lo["landed"]["r4000s1"], lo["reseed"].get("r4000s2"))):
        for m in ("extended", "declared"):
            fs = [x[m]["v"]["f"] for x in (s1, s2) if x]
            g = float(np.exp(np.mean(np.log(fs))))
            cs[f"{arm}_{m}"] = dict(f4000=fs, f4000_gmean=g, f2000_seed1=f2000[arm][m], corrected_slope_seed1=base_slope[arm] + math.log2(fs[0] / f2000[arm][m]),
                                    corrected_slope_seed2=base_slope[arm] + math.log2(fs[-1] / f2000[arm][m]) if len(fs) > 1 else None, corrected_slope_gmean=base_slope[arm] + math.log2(g / f2000[arm][m]))
    out["long_corrected_slope"] = cs
    out["long_corrected_slope_note"] = "landed swap3 readings: results/e4_fss_swap3/analysis.json part2 (" + ", ".join(k for k in s3a if "octave" in k) + ")"
    return out


def cmd_analyze(a):
    res = dict(analyzed_at=utcnow())
    for name, fn in (("first_transition", ft_analysis), ("heat", heat_analysis), ("panel", panel_analysis), ("long", long_analysis)):
        if a.only and name not in a.only:
            continue
        t = time.time(); res[name] = fn(); print(name, f"{time.time() - t:.0f}s", flush=True)
    if not a.only:
        res["derived"] = derived(res)
    p = ROOT / ("analysis.json" if not a.only else f"analysis_{'_'.join(a.only)}.json")
    if not a.only and p.exists():
        pass
    jdump(res, p); print("wrote", p)
    if not a.only:
        write_tables(res)


# ---------------------------------------------------------------------------------------------------------------------
# coordination and status
# ---------------------------------------------------------------------------------------------------------------------
def n_running():
    n = 0
    if claim_dir().exists():
        for c in claim_dir().iterdir():
            if not (c / "done").exists() and not any(c.glob("rc*")):
                n += 1
    return n


def cmd_coord(a):
    n = 0 if a.zero else n_running()
    jdump(dict(agent="clln_edges_rkm_reseed_agent",
               task="clln-edges E4 (task clln-e4-rkm-reseed): more draws for the RKM thread's three-draw claims (swap pairs, heat law, real-data panels, long chain); CPU only, single-thread torch lanes on logical cores 3, 6, 7, 8, 13, 16, 24, 25, no GPU",
               proc_pattern="e4_rkm_reseed.py", updated=utcnow(), using=dict(cpu_cores=n, gpu_procs=0, gpu_note="none"),
               granted_to_peer=dict(cpu_cores=32 - n, gpu_procs=8, note="this task holds at most its eight named cores (coordinator's brief, 2026-11-03); the ngspice replica on cores 9 to 11 may slow, which the author allowed"),
               requests_to_peer=[], marginal_utility="moderate: error bars of landed RKM claims; rows costed in results/e4_rkm_reseed/bench.json",
               status=("finished" if a.zero else f"{n} lanes running")), COORD)


def cmd_status(a):
    cmd_queue(a)
    print("running", n_running(), "load", open("/proc/loadavg").read().split()[0])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("setup"); sub.add_parser("queue"); sub.add_parser("status"); sub.add_parser("plan")
    s = sub.add_parser("bench"); s.add_argument("--groups", nargs="+", default=list(GROUPS)); s.add_argument("--arm"); s.add_argument("--n-upd", type=int, default=5); s.add_argument("--core", type=int, default=-1)
    s = sub.add_parser("run"); s.add_argument("--row", required=True)
    s = sub.add_parser("lane"); s.add_argument("--core", type=int, required=True)
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true")
    s = sub.add_parser("declare"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", default="")
    s = sub.add_parser("analyze"); s.add_argument("--only", nargs="*"); sub.add_parser("figures")
    a = p.parse_args(argv)
    if a.cmd == "plan":
        for r in plan_rows():
            print(json.dumps(r))
        return
    fn = globals().get("cmd_" + a.cmd)
    if fn is None:
        print("not yet written:", a.cmd); sys.exit(2)
    fn(a)


if __name__ == "__main__":
    main()
