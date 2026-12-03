"""Task clln-e4-rkm-physical-2: Part AU's physical corrections placed on the thread's sizes, the real latch offsets in the loop, and binarized MNIST on
the circuit (RESEARCH_PLAN.md 13.1, the RKM thread; a scout on experiments/e4_rkm_physical.py through install() / restore()).

Part 1  the settling along the thread's landed rows: no landed row stores its W walk on main (every W_steps.npz / spectra.npz is untracked and the scouts'
        worktrees are gone), so each row is REPLAYED from its config.json on its deterministic stream (the init by seed, the minibatch stream numpy
        default_rng(seed) with one draw of chi_chains at every landed chi checkpoint, the torch generator 1000 + seed; `ReplayWalk`), checked against the
        landed metrics at every checkpoint (w_rms, w_absmax to the digit; sv1 at five checkpoints), and at every checkpoint each node's conductance sum
        M_j = sum |w| + |bias| + g_leak (Part AU's field denominator) is stored: the pruned fractions, the RC settling at 50 fF and 5 fF against the strobes
        of 2.5 GHz (192 ps) and 1 GHz (480 ps), and the implied heat deficit through Part AU's calibration.
Part 2  Part AU's latch row at (24, 8) with the input pair of every latch carrying a Pelgrom draw (the 24 draws of part3.json on the 24 visible latches,
        eight further draws of the same stream on the hidden latches), its ideal twin (the sign comparator with the measured node-referred offsets), the
        trim rows (the hidden comparators trimmed statically at the init by Part Z's rule b_j = t_q M_j / (v0/2 - |t_q|), the trim a fixed bias conductance
        pair, unclipped) and the control (the chain arm from the same init, stream and rate, plus Part AU's landed ideal and latch rows), read with Part Z's
        pinned fraction, within-chain and free-subset chi on the chains of the physical and the chain estimator.
Part 3  binarized MNIST 7x7 at (49, 49) on the ideal arm with the physical estimator at Part AF's rate, beta and trainable biases through the first
        transition and the mean mode's saturation (2000 updates), the chain beside it from the same stream (which reproduces Part AF's landed row), the
        readings as the chip reads them on the training chains at every update: the flip counter, each layer's signed flip-weighted comparator input (the
        heat, Part AH), the bank energy from Part AH's comparator curve, and the basis-free count (Part AL) at the physical checkpoints.

Commands: declare, amend, offsets, bench, part1 (a lane over the landed rows), run --arm, lane, analyze, figures, coord, status. CPU only, one single-thread
process per lane (cores 2 and 5).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_physical as E  # noqa: E402
from experiments.e4_rkm_mismatch2 import chain_reading as z_chain_reading  # noqa: E402
from experiments.e4_rkm_mnist_law_2 import basis_free_count  # noqa: E402

EXP = "e4_rkm_physical_2"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_physical_2_agent.json")
utcnow, jdump, jload = base.utcnow, base.jdump, base.jload
LANDED_AU = results_dir("e4_rkm_physical")
DETECTOR_CURVE = results_dir("e4_rkm_detector") / "comparator_curve.json"
_ORIG = {}

# the landed rows Part 1 replays: Part -> results directory (all on main)
PARTS = {"P": "e4_rkm_bachtis", "Q": "e4_rkm_offdiag", "T": "e4_rkm_disorder", "V": "e4_rkm_dissipation", "AH": "e4_rkm_detector",
         "AM": "e4_fss_mnist28", "AR": "e4_fss_mnist28_dense", "AS": "e4_fss_mnist28_pair", "AF": "e4_rkm_mnist_law", "AU": "e4_rkm_physical"}
# every planted set of the thread has the same construction (c, noise, n_samples, seed); the MNIST sets are the collapse scout's loader at pool 4 / 2 / 1
DATASETS = dict(C.DATASETS)
for _n in (100, 200, 250, 283, 400, 500, 566, 1000, 1600, 2000, 4000):
    DATASETS[f"planted{_n}"] = dict(kind="planted", n_v=_n, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0)
DATASETS["mnist28"] = dict(kind="mnist", pool=1, n_v=784)
STROBES = {"2.5GHz": 0.48 / 2.5e9, "1GHz": 0.48 / 1.0e9}          # the strobe times (the strobe at 0.48 T of the cycle, Part AU)
CAPS = {"50fF": 50e-15, "5fF": 5e-15}
M_LINE = 3e-4                                                       # S, the node conductance at which Part AU's pruned node reached RC 170 ps at 50 fF
PRUNE_FRAC = 0.1                                                    # a node under 0.1 x the init's median M counts as pruned


def install():
    """Move Part AU's root and coordination file (and the collapse driver's root and dataset table) to this task's: never at import."""
    if _ORIG:
        return
    _ORIG.update(E_ROOT=E.ROOT, E_COORD=E.COORD, C_ROOT=C.ROOT, C_DATASETS=dict(C.DATASETS))
    E.ROOT = ROOT; E.COORD = COORD; C.ROOT = ROOT; C.DATASETS.update(DATASETS)


def restore():
    if not _ORIG:
        return
    E.ROOT = _ORIG["E_ROOT"]; E.COORD = _ORIG["E_COORD"]; C.ROOT = _ORIG["C_ROOT"]
    for k in list(C.DATASETS):
        if k not in _ORIG["C_DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()


def log(path, msg):
    E.log(path, msg)


def claim(key):
    d = ROOT / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        (d / key).mkdir(); return True
    except FileExistsError:
        return False


def load_metrics(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    M = {}
    for k in rows[0]:
        vals = []
        for r in rows:
            v = r.get(k, "")
            try:
                vals.append(float(v) if v != "" else float("nan"))
            except ValueError:
                vals.append(float("nan"))
        M[k] = np.array(vals)
    return M


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the settling along the landed rows (the walk replayed, M_j per node per checkpoint)
# ---------------------------------------------------------------------------------------------------------------------
def landed_rows(parts=None):
    """The landed circuit rows of the named Parts: arm paper (or the sigma_q 0 arms of Part T), finished, not a bench / pilot / smoke row."""
    out = []
    for P, d in PARTS.items():
        if parts and P not in parts:
            continue
        root = results_dir(d)
        for c in sorted(glob.glob(str(root / "runs" / "*" / "config.json"))):
            cfg = jload(c); rd = Path(c).parent
            if P == "AU":
                if cfg.get("arm") != "chain":
                    continue
            else:
                if cfg.get("spec", {}).get("model") != "rkm" or cfg.get("sigma_q", 0.0) not in (0, 0.0):
                    continue
                if cfg.get("arm") not in ("paper", "paper_q0", "frozen_q0"):
                    continue
            if cfg.get("tag", "") in ("bench", "pilot", "smoke", "replay") or "bench" in rd.name or "pilot" in rd.name or "smoke" in rd.name:
                continue
            if not (rd / "metrics.csv").exists() or not (rd / "log.txt").exists() or "done" not in open(rd / "log.txt").read():
                continue
            out.append(dict(part=P, id=rd.name, dir=str(rd), cfg=cfg))
    return out


class ReplayWalk:
    """The collapse scout's Run.update on its deterministic stream, without the chain estimator: the same init, minibatch draws and torch generator; at
    every landed chi checkpoint one draw of chi_chains rows (replace=True) is consumed as the landed estimator consumed it. Records per checkpoint the
    per-node conductance sums of both layers, w_rms and w_absmax (the identity check against the landed metrics) and sv1 at a few checkpoints."""

    def __init__(self, rec, data):
        cfg = rec["cfg"]; S = cfg["setting"]; self.rec, self.cfg, self.S = rec, cfg, S
        self.part = rec["part"]
        if self.part == "AU":
            self.n_v, self.n_h = cfg["n_v"], cfg["n_h"]; self.seed = cfg["seed"]; self.rate = cfg["rate"]; self.batch = S["batch"]; self.k = S["k_pcd"]
            self.freeze_bias = True; self.chi_chains = S["chi_chains"]; self.steps = cfg["steps"]
            self.model = E.PhysicalRKM(self.n_v, self.n_h, self.seed, S, comparator="ideal").m
            self.half = 0.5 * S["v0"]; self.w_max = S["w_max"]
        else:
            self.n_v, self.n_h = cfg["n_v"], cfg["nh"]; self.seed = cfg["seed"]; self.rate = cfg["rate"]; self.batch = cfg["batch"]; self.k = cfg["k"]
            self.freeze_bias = bool(cfg.get("freeze_bias", False)) or bool(cfg.get("spec", {}).get("freeze_bias", False))
            self.chi_chains = S["chi_chains"]; self.steps = cfg["steps"]
            self.model = C.make_rkm(self.n_v, self.n_h, self.seed, "cpu", S); self.half = self.model.half; self.w_max = 8e-3
        self.X = torch.tensor(data["spins"] * self.half, dtype=torch.float64)
        self.gen = torch.Generator().manual_seed(1000 + self.seed); self.rng = np.random.default_rng(self.seed)
        idx = self.rng.choice(self.X.shape[0], self.batch, replace=True)
        self.x_free = self.X[idx].clone(); self.y_free = None
        self.g_leak = S["g_leak"]

    def update(self):
        m = self.model
        xb = self.X[self.rng.choice(self.X.shape[0], self.batch, replace=False)]
        yd = m.data_hidden(xb, self.gen); sd = m.pair_stats_from_samples(xb, yd)
        self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen); sf = m.pair_stats_from_samples(self.x_free, self.y_free)
        s = m.sgn(m.W)
        if self.freeze_bias:
            m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), torch.zeros_like(m.a), torch.zeros_like(m.b), w_max=self.w_max)
        else:
            sa, sb = m.sgn(m.a), m.sgn(m.b)
            m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), -self.rate * sa * (sd["da2"] - sf["da2"]), -self.rate * sb * (sd["db2"] - sf["db2"]), w_max=self.w_max)

    def node_sums(self):
        m = self.model; wa = m.W.abs()
        return (wa.sum(1) + m.a.abs() + self.g_leak).numpy().copy(), (wa.sum(0) + m.b.abs() + self.g_leak).numpy().copy()


def settle_summary(Mv, Mh, M0_med_v, M0_med_h):
    """Per checkpoint from the two layers' conductance sums: the minima, medians, pruned fractions (under PRUNE_FRAC x the init median; under M_LINE),
    the largest RC at each capacitance over each strobe."""
    out = dict(M_min_v=float(Mv.min()), M_min_h=float(Mh.min()), M_med_v=float(np.median(Mv)), M_med_h=float(np.median(Mh)),
               frac_pruned_v=float((Mv < PRUNE_FRAC * M0_med_v).mean()), frac_pruned_h=float((Mh < PRUNE_FRAC * M0_med_h).mean()),
               frac_under_line_v=float((Mv < M_LINE).mean()), frac_under_line_h=float((Mh < M_LINE).mean()),
               n_under_line=int((Mv < M_LINE).sum() + (Mh < M_LINE).sum()))
    Mmin = min(out["M_min_v"], out["M_min_h"])
    for cn, cv in CAPS.items():
        for sn, ts in STROBES.items():
            out[f"rc_over_strobe_{cn}_{sn}"] = float(cv / Mmin / ts)
    return out


def c_crit_pF(series, t_strobe=STROBES["2.5GHz"]):
    """The critical node capacitance (pF) of a row: the smallest node conductance over the row (both layers, every checkpoint) times the strobe time,
    the capacitance at which the slowest node's RC would equal the strobe."""
    return float(min(min(r["M_min_v"], r["M_min_h"]) for r in series) * t_strobe * 1e12)


def replay_row(rec, every_store=None, fresh=False):
    """Replay one landed row; store part1/<id>.json (the series and the identity) and part1/<id>.npz (M_v(t), M_h(t); untracked)."""
    rid = f"{rec['part']}_{rec['id']}"; outp = ROOT / "part1" / f"{rid}.json"
    if outp.exists() and not fresh:
        return jload(outp)
    if not claim(f"part1_{rid}"):
        return None
    (ROOT / "part1").mkdir(parents=True, exist_ok=True)
    lp = ROOT / "part1" / "log.txt"
    cfg = rec["cfg"]; ds = cfg["dataset"] if rec["part"] != "AU" else f"planted{cfg['n_v']}"
    if rec["part"] == "AU":
        data = E.get_data(cfg["n_v"], cfg["setting"])
    else:
        data = C.get_data(ds)
    M = load_metrics(Path(rec["dir"]) / "metrics.csv")
    steps = M["step"].astype(int); chi_steps = set(steps[np.isfinite(M["chi_u1"])].tolist()) if "chi_u1" in M else set()
    ck_steps = set(steps.tolist())
    sv_check = sorted(set([int(steps[0]), int(steps[len(steps) // 4]), int(steps[len(steps) // 2]), int(steps[3 * len(steps) // 4]), int(steps[-1])]))
    rw = ReplayWalk(rec, data)
    t0 = time.time(); log(lp, f"replay {rid} n_v {rw.n_v} n_h {rw.n_h} steps {rw.steps} checkpoints {len(ck_steps)} chi checkpoints {len(chi_steps)} freeze_bias {rw.freeze_bias}")
    Mv0, Mh0 = rw.node_sums(); M0_med_v, M0_med_h = float(np.median(Mv0)), float(np.median(Mh0))
    series = []; Mv_t = []; Mh_t = []; ident = []
    def checkpoint(step):
        Mv, Mh = rw.node_sums(); W = rw.model.W.numpy()
        row = dict(step=int(step), **settle_summary(Mv, Mh, M0_med_v, M0_med_h))
        i = int(np.where(steps == step)[0][0])
        row["w_rms_landed"] = float(M["w_rms"][i]) if "w_rms" in M else float("nan"); row["w_rms"] = float(W.std())
        row["w_absmax_landed"] = float(M["w_absmax"][i]) if "w_absmax" in M else float("nan"); row["w_absmax"] = float(np.abs(W).max())
        row["weff_u1_landed"] = float(M["weff_u1"][i]) if "weff_u1" in M else float("nan")
        row["chi_u1_landed"] = float(M["chi_u1"][i]) if "chi_u1" in M else float("nan")
        if step in sv_check and "sv1" in M:
            row["sv1"] = float(np.linalg.svd(W, compute_uv=False)[0]); row["sv1_landed"] = float(M["sv1"][i])
        series.append(row); Mv_t.append(Mv); Mh_t.append(Mh)
        if step in chi_steps:
            rw.rng.choice(rw.X.shape[0], rw.chi_chains, replace=True)
    checkpoint(0)
    last = int(steps[-1])
    for step in range(1, last + 1):
        rw.update()
        if step in ck_steps:
            checkpoint(step)
        if step % 2000 == 0:
            log(lp, f"  {rid} step {step} {time.time() - t0:.0f}s M_min {min(Mv_t[-1].min(), Mh_t[-1].min()):.3e}")
    dw = np.array([abs(r["w_rms"] - r["w_rms_landed"]) for r in series]); dmax = np.array([abs(r["w_absmax"] - r["w_absmax_landed"]) for r in series])
    dsv = [abs(r["sv1"] - r["sv1_landed"]) for r in series if "sv1" in r]
    out = dict(id=rid, part=rec["part"], landed_id=rec["id"], dataset=ds, n_v=rw.n_v, n_h=rw.n_h, seed=rw.seed, rate=rw.rate, steps=last, freeze_bias=rw.freeze_bias,
               M0_med_v=M0_med_v, M0_med_h=M0_med_h, M0_min_v=float(Mv0.min()), M0_min_h=float(Mh0.min()),
               identity=dict(w_rms_maxdiff=float(np.nanmax(dw)), w_absmax_maxdiff=float(np.nanmax(dmax)), sv1_maxdiff=float(max(dsv)) if dsv else None, n_checkpoints=len(series)),
               seconds=time.time() - t0, series=series)
    # the per-row summary: the first crossing of each strobe fraction, the pruned fractions at the chi peak and at the end
    chi = np.array([r["chi_u1_landed"] for r in series]); st = np.array([r["step"] for r in series])
    i_pk = int(np.nanargmax(chi)) if np.isfinite(chi).any() else None
    out["chi_peak_step"] = int(st[i_pk]) if i_pk is not None else None
    out["at_peak"] = {k: series[i_pk][k] for k in series[i_pk] if k.startswith(("M_", "frac", "rc_", "n_under"))} if i_pk is not None else None
    out["at_end"] = {k: series[-1][k] for k in series[-1] if k.startswith(("M_", "frac", "rc_", "n_under"))}
    out["M_min_over_init_med_end"] = min(series[-1]["M_min_v"] / M0_med_v, series[-1]["M_min_h"] / M0_med_h)
    out["M_min_over_init_med_min"] = float(min(min(r["M_min_v"] / M0_med_v, r["M_min_h"] / M0_med_h) for r in series))
    for key in ("rc_over_strobe_50fF_2.5GHz", "rc_over_strobe_50fF_1GHz", "rc_over_strobe_5fF_2.5GHz"):
        for thr, name in ((0.25, "quarter"), (1.0, "one")):
            cross = [r["step"] for r in series if r[key] >= thr]
            out[f"first_step_{key}_{name}"] = int(cross[0]) if cross else None
    out["rc_max_over_strobe_50fF_2.5GHz"] = float(max(r["rc_over_strobe_50fF_2.5GHz"] for r in series))
    out["C_crit_pF_2.5GHz"] = c_crit_pF(series)                                                     # the capacitance at which RC_max = strobe
    out["travel"] = float(rw.rate * last * (0.5 * rw.half) ** 2 / cfg["setting"]["sigma0"]) if False else float(rw.rate * last * rw.half ** 2 / cfg["setting"]["sigma0"])
    jdump(out, outp)
    np.savez_compressed(ROOT / "part1" / f"{rid}.npz", steps=st, M_v=np.array(Mv_t), M_h=np.array(Mh_t))
    log(lp, f"done {rid} {out['seconds']:.0f}s identity w_rms {out['identity']['w_rms_maxdiff']:.1e} sv1 {out['identity']['sv1_maxdiff']} "
            f"M_min/med end {out['M_min_over_init_med_end']:.3f} rc/strobe max {out['rc_max_over_strobe_50fF_2.5GHz']:.2e} pruned end v {series[-1]['frac_pruned_v']:.3f} h {series[-1]['frac_pruned_h']:.3f}")
    return out


def cmd_part1(a):
    install(); torch.set_num_threads(1)
    rows = landed_rows(a.parts)
    if a.max_n:
        rows = [r for r in rows if max(r["cfg"].get("n_v", 0), r["cfg"].get("nh", r["cfg"].get("n_h", 0))) <= a.max_n]
    if a.ids:
        rows = [r for r in rows if r["id"] in a.ids]
    if a.reverse:
        rows = rows[::-1]
    print(len(rows), "rows", flush=True)
    for rec in rows:
        replay_row(rec, fresh=a.fresh)


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the offsets (the 24 landed draws plus eight of the same stream, measured node-referred by Part AU's bisection)
# ---------------------------------------------------------------------------------------------------------------------
def measure_offset(S, mismatch, bracket=0.5, n_iter=18):
    """Part AU's bisection (cmd_part3 (c)): the latch through the dividers with the threshold noise off, the node driven through a 1 mS edge; the
    node-referred dv at which the decision flips. bracket widened to +-0.5 V (two of the 24 landed draws fell outside +-0.2 V)."""
    from experiments.e4_rkm_collapse import run_tran_vectors

    def decide(dvs):
        G = 1e-3; g = S["g_leak"]; v0 = S["v0"]
        Vc = ((G + g) * (v0 / 2 + np.asarray(dvs)) - g * v0) / G
        rows01 = (Vc / v0)[:, None]
        net, save = E.half_step_netlist(np.eye(1) * G, np.zeros(1), rows01, 1e-12, 1, S, latch=True, mismatch=mismatch)
        r = run_tran_vectors(net, save); rd = E.read_half_step(r, save, 1, 1, rows01.shape[0], rows01, True, S)
        return rd["dec"][:, 0]
    lo, hi = -bracket, bracket
    d = decide([lo, hi])
    if d[0] == d[1]:
        return float("nan")
    for _ in range(n_iter):
        mid = 0.5 * (lo + hi); dm = decide([mid])[0]
        if dm == d[0]:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cmd_offsets(a):
    """The 32 Pelgrom draws (the landed 24 of part3.json are the first 24 of numpy default_rng(17) at sigma_vt; eight more from the same stream) and their
    node-referred offsets; the assignment: visible latches i take draws 0..23 (the landed ones), hidden latches j take draws 24..31."""
    install()
    p3 = jload(LANDED_AU / "part3" / "part3.json")["pelgrom"]
    S = dict(E.SETTING); S["tstep"] = 1e-12; S["opts"] = S["opts_fine"]
    sig_vt = p3["sigma_vt_per_device_V"]
    draws = np.random.default_rng(17).standard_normal((32, 2)) * sig_vt
    assert np.allclose(draws[:24], np.array(p3["draws_V"])), "the first 24 draws must be the landed ones"
    offs = []; t0 = time.time()
    for i in range(32):
        o = measure_offset(S, draws[i:i + 1], bracket=a.bracket)
        offs.append(o); print(i, draws[i], f"{o:.5f}" if np.isfinite(o) else o, f"{time.time() - t0:.0f}s", flush=True)
    offs = np.array(offs)
    landed = np.array(p3["offset_node_referred_V"], dtype=float)
    agree = np.nanmax(np.abs(offs[:24] - landed)[np.isfinite(landed)])
    out = dict(when=utcnow(), sigma_vt_per_device_V=sig_vt, A_VT_mV_um=p3["A_VT_mV_um"], draws_V=draws.tolist(), offset_node_referred_V=offs.tolist(),
               landed_offsets_V=landed.tolist(), max_abs_diff_vs_landed_V=float(agree), n_nan=int((~np.isfinite(offs)).sum()), bracket_V=a.bracket,
               assignment=dict(visible="draws 0..23 (the landed 24) on visible latches i = 0..23", hidden="draws 24..31 on hidden latches j = 0..7"),
               offsets_h_V=offs[24:32].tolist(), offsets_v_V=offs[:24].tolist(), draws_h_V=draws[24:32].tolist(), draws_v_V=draws[:24].tolist(),
               rms_node_referred_V=float(np.nanstd(offs)), rms_h_V=float(np.nanstd(offs[24:32])), rms_v_V=float(np.nanstd(offs[:24])),
               sigma_t_h_V=p3["sigma_t_h_V"], sigma_t_v_V=p3["sigma_t_v_V"], rms_h_over_sigma_t=float(np.nanstd(offs[24:32]) / p3["sigma_t_h_V"]),
               rms_v_over_sigma_t=float(np.nanstd(offs[:24]) / p3["sigma_t_v_V"]), seconds=time.time() - t0)
    (ROOT / "part2").mkdir(parents=True, exist_ok=True); jdump(out, ROOT / "part2" / "offsets.json"); print(json.dumps({k: v for k, v in out.items() if "draws" not in k and "offsets_" not in k and k != "offset_node_referred_V"}, indent=1))


def load_offsets():
    o = jload(ROOT / "part2" / "offsets.json")
    th = np.array(o["offsets_h_V"], dtype=float); tv = np.array(o["offsets_v_V"], dtype=float)
    return dict(t_q_h=th, t_q_v=tv, draws_h=np.array(o["draws_h_V"]), draws_v=np.array(o["draws_v_V"]), rec=o)


# ---------------------------------------------------------------------------------------------------------------------
# the rows of Parts 2 and 3
# ---------------------------------------------------------------------------------------------------------------------
class PhysicalRKM2(E.PhysicalRKM):
    """Part AU's physical machine with (i) fixed node-referred comparator offsets on the ideal arm (dec = sign(z - t - t_q): the cheap twin of the
    mismatched latch) and (ii) the latch's input-pair mismatch (delvto draws) on the latch arm, both per layer."""

    def __init__(self, n_v, n_h, seed, S, comparator="ideal", mismatch=None, offset_node=None, beta=None):
        super().__init__(n_v, n_h, seed, S, comparator=comparator, mismatch=mismatch)
        self.offset_node = offset_node                   # dict(h=(N_h,), v=(N_v,)) volts, node-referred, or None

    def half_step(self, s_clamped, free_is_hidden, comparator=None):
        comparator = comparator or self.comparator
        out = super().half_step(s_clamped, free_is_hidden, comparator)
        if comparator == "ideal" and self.offset_node is not None:
            off = self.offset_node["h" if free_is_hidden else "v"]
            out["dec"] = np.where(out["dv"] - self.S["r_att"] * off[None] >= 0, 1.0, -1.0)
        return out


def heat_terms2(ch, z, s_old, s_new, layer, sigma_t, curve=None):
    """Part AU's heat_terms plus the chip's readings of Part AH: the signed flip-weighted comparator input q = sum over flipped of s'_j a_j (one
    layer; q_h + q_v = lin / L1), the unsigned u = sum over flipped of |a_j|, the flip count, and the bank energy from Part AH's curve E(|z|, flipped)
    (|z| node-referred volts, the detector scout's convention), per row of the batch."""
    a = torch.as_tensor(z / sigma_t, dtype=torch.float64)
    _, L = ch.p_and_L(a); L = L.numpy(); a = a.numpy()
    ds = s_new - s_old; fl = ds != 0
    M = (ch.M_h() if layer == "h" else ch.M_v()).numpy()
    F = 2.0 * z * M[None]
    out = dict(sig=0.5 * (ds * L).sum(1), lin=0.5 * ch.L1 * (ds * a).sum(1), dE=-(F * ds).sum(1), flip=fl.mean(1), nflip=fl.sum(1),
               q=np.where(fl, s_new * a, 0.0).sum(1), u=np.where(fl, np.abs(a), 0.0).sum(1))
    if curve is not None:
        out["E_bank"] = curve.energy_np(np.abs(z), fl).sum(1)
    return out


def chain_samples(ch, v0, n_sweeps, gen, burn):
    """A block-Gibbs chain on the comparison chain (the probit on the gain-scaled fields with the static field and the offset shifts), returning the
    post-burn spin samples (T, B, N) of both layers (int8), with Part AU's heat bookkeeping per sweep: the same draws as rkm_noneq.run_chain (one (B, N_h)
    then one (B, N_v) uniform per sweep)."""
    v = v0.double(); W = ch.W; gh = ch.gain_h(); gv = ch.gain_v()
    bh = ch.b + ch.field_h; av_ = ch.a + ch.field_v
    h = ch.sample_h(v, gen)
    V, H = [], []; per = {k: [] for k in ("lin", "sig", "flips", "q_h", "q_v", "E_bank")}
    for t in range(n_sweeps):
        ah = (v @ W + bh[None]) * gh[None] + ch.shift_h[None]; p, L = ch.p_and_L(ah)
        uu = torch.rand(ah.shape, generator=gen, dtype=torch.float64); h_new = torch.where(uu < p, 1.0, -1.0).double(); dh = h_new - h; flh = dh != 0
        av = (h_new @ W.T + av_[None]) * gv[None] + ch.shift_v[None]; p2, L2 = ch.p_and_L(av)
        uu = torch.rand(av.shape, generator=gen, dtype=torch.float64); v_new = torch.where(uu < p2, 1.0, -1.0).double(); dv = v_new - v; flv = dv != 0
        per["lin"].append((0.5 * ch.L1 * ((dh * ah).sum(1) + (dv * av).sum(1))).numpy()); per["sig"].append((0.5 * ((dh * L).sum(1) + (dv * L2).sum(1))).numpy())
        per["flips"].append((flh.sum(1) + flv.sum(1)).double().numpy())
        per["q_h"].append(torch.where(flh, h_new * ah, torch.zeros_like(ah)).sum(1).numpy()); per["q_v"].append(torch.where(flv, v_new * av, torch.zeros_like(av)).sum(1).numpy())
        h, v = h_new, v_new
        if t >= burn:
            V.append(v.to(torch.int8).numpy()); H.append(h.to(torch.int8).numpy())
    return dict(v=np.array(V), h=np.array(H), **{k: np.array(x) for k, x in per.items()})


def samples_reading(Vs, Hs, U, V, per, n_v, n_h, k=2):
    """From post-burn samples Vs (T, B, N_v), Hs (T, B, N_h) (+-1) and the per-sweep heat terms: the thread's chi along (u_i, v_i) (the paramagnet-1/N
    normalization of the physical driver), the connected chiabs, the magnetizations, Part Z's within-chain, pinned and free-subset readings along (u1, v1),
    the basis-free count of Part AL from the chains' time means, the heat and flips per sweep (post-burn mean)."""
    T, B, _ = Vs.shape; burn = per["lin"].shape[0] - T
    out = {}
    Xv = torch.tensor(Vs, dtype=torch.float32); Xh = torch.tensor(Hs, dtype=torch.float32)
    Mv = (Xv @ torch.tensor(U[:, :k], dtype=torch.float32)).double().numpy() / n_v     # (T, B, k)
    Mh = (Xh @ torch.tensor(V[:, :k], dtype=torch.float32)).double().numpy() / n_h
    for pre, M, n in (("", Mv, n_v), ("h", Mh, n_h)):
        Mf = M.reshape(-1, k); mabs, mmean, m2, m4, binder, chiabs = C.connected_moments(Mf, n); chi = n * Mf.var(0)
        for i in range(k):
            out[f"chi{pre}_u{i + 1}"] = float(chi[i]); out[f"chiabs{pre}_u{i + 1}"] = float(chiabs[i]); out[f"mabs{pre}_u{i + 1}"] = float(mabs[i]); out[f"m2{pre}_u{i + 1}"] = float(m2[i])
    z = z_chain_reading(Mv[:, :, 0], Xv, U[:, 0], mh=Mh[:, :, 0], Y=Xh, v1=V[:, 0])
    out.update({f"z_{kk}": (float(vv) if isinstance(vv, (int, float, np.floating)) else vv) for kk, vv in z.items()})
    # Part Z's quantities are in the paramagnet-1 normalization (var(u . s)); the thread's chi here is var / N: both kept, the ratio to the control is what is read
    vc = Vs.astype(np.float64).mean(0); hc = Hs.astype(np.float64).mean(0)
    sv_c, ev_c, n_cvh, n_cvv = basis_free_count(vc, hc, n_v, n_h)
    out["bf_cvh_sv"] = sv_c[:4].tolist(); out["bf_n_modes_cvh"] = n_cvh; out["bf_n_modes_cvv"] = n_cvv
    for kk in ("lin", "sig", "flips", "q_h", "q_v", "E_bank"):
        if kk in per:
            out[f"{kk}_mean"] = float(per[kk][burn:].mean())
    out["sig_sigma_lin_cv"] = out["lin_mean"]; out["flips"] = out["flips_mean"]
    return out


class Row2(E.Row):
    """One row of Part 2 or Part 3. arms: phys_ideal | phys_latch | chain, with the options mismatch (the latch's delvto draws), offsets (fixed
    node-referred comparator offsets: on the ideal arm in the comparator, on the chain arm as the link-argument shift -t_q / sigma_t), trim ("", "h", "hv":
    the static bias trim at the init), freeze_bias, a dataset (planted<n_v> or mnist7), beta, rate, steps, the chi schedule and the physical estimator's
    schedule. Every arm takes the same init W, the same minibatch stream and the same rate."""

    def __init__(self, arm, shape, seed, S, steps, tag, rate, dataset=None, offsets=None, mismatch=None, trim="", freeze_bias=True, chi_steps=None, phys_steps=None,
                 phys_small_steps=None, curve=None, part=2):
        self.S = S = dict(S); self.arm, self.shape, self.seed, self.tag, self.part = arm, shape, seed, tag, part
        n_v, n_h = [int(x) for x in shape.split("x")]; self.n_v, self.n_h = n_v, n_h
        self.steps = steps; self.rate = rate; self.freeze_bias = freeze_bias; self.trim = trim
        self.id = f"{arm}_{shape}_s{seed}{('_' + tag) if tag else ''}"; self.dir = ROOT / "runs" / self.id; self.dir.mkdir(parents=True, exist_ok=True)
        if dataset is None or dataset.startswith("planted"):
            D = E.get_data(n_v, S)
        else:
            D = C.get_data(dataset)
        self.D = D; self.dataset = dataset or f"planted{n_v}"
        mean_dir = D["mean"] / np.linalg.norm(D["mean"]); self.modes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :4]], 1)
        self.spins = D["spins"].astype(np.float64)
        self.rng = np.random.default_rng(seed); self.gen = torch.Generator().manual_seed(1000 + seed)
        self.half = 0.5 * S["v0"]
        comp = "latch" if arm == "phys_latch" else "ideal"
        mm = None if (mismatch is None or arm != "phys_latch") else dict(h=np.asarray(mismatch["draws_h"]), v=np.asarray(mismatch["draws_v"]))
        self.offsets = offsets                      # dict(t_q_h (N_h,), t_q_v (N_v,)) volts or None
        on = None if (offsets is None or arm != "phys_ideal") else dict(h=np.asarray(offsets["t_q_h"]), v=np.asarray(offsets["t_q_v"]))
        self.phys = PhysicalRKM2(n_v, n_h, seed, S, comparator=comp, mismatch=mm, offset_node=on)
        self.m = self.phys.m
        if trim and offsets is not None:
            m = self.m; Mh = m.W.abs().sum(0) + m.cfg.g_leak; Mv = m.W.abs().sum(1) + m.cfg.g_leak
            th = torch.as_tensor(offsets["t_q_h"], dtype=torch.float64); tv = torch.as_tensor(offsets["t_q_v"], dtype=torch.float64)
            if "h" in trim:
                m.b = th * Mh / (m.half - th.abs())
            if "v" in trim:
                m.a = tv * Mv / (m.half - tv.abs())
            self.trim_b0 = m.b.numpy().copy(); self.trim_a0 = m.a.numpy().copy()
        self.W_init = self.W().copy()
        idx = self.rng.choice(self.spins.shape[0], S["batch"], replace=True)
        self.x_free = self.spins[idx].copy(); self.y_free = None
        self.metrics = []; self.W_steps = []; self.W_step_ids = []; self.phys_chi = []; self.train_log = []
        self.chi_steps = set(chi_steps) if chi_steps is not None else None
        self.phys_steps = set(phys_steps or []); self.phys_small_steps = set(phys_small_steps or [])
        self.curve = curve
        self.t0 = time.time()
        self.config = dict(id=self.id, arm=arm, shape=shape, n_v=n_v, n_h=n_h, seed=seed, steps=steps, rate=rate, setting=S, tag=tag, dataset=self.dataset, part=part,
                           sigma_t_h_V=self.phys.sigma_t_h, sigma_t_v_V=self.phys.sigma_t_v, comparator=self.phys.comparator, bias_frozen=freeze_bias, trim=trim,
                           mismatch=mm is not None, offsets=offsets is not None, offsets_rms_h_V=float(np.std(offsets["t_q_h"])) if offsets is not None else 0.0,
                           offsets_rms_v_V=float(np.std(offsets["t_q_v"])) if offsets is not None else 0.0,
                           trim_b_S=self.m.b.numpy().tolist() if trim else None, trim_a_S=self.m.a.numpy().tolist() if trim else None,
                           chi_steps=sorted(self.chi_steps) if self.chi_steps is not None else None, phys_steps=sorted(self.phys_steps), phys_small_steps=sorted(self.phys_small_steps))
        jdump(self.config, self.dir / "config.json")

    # ----- the chain arm's half steps carry the offsets as the comparator's shift ---------------------------------------------
    def _off(self, layer):
        if self.offsets is None or self.arm != "chain":
            return None
        return torch.as_tensor(self.offsets["t_q_h" if layer == "h" else "t_q_v"], dtype=torch.float64)

    def hidden_step(self, s_v):
        if self.arm == "chain":
            x = torch.as_tensor(s_v * self.half); y = self.m.binarize(self.m.relax_y(x), self.n_v, self.gen, self._off("h"), "h"); return (y / self.half).numpy(), None
        return super().hidden_step(s_v)

    def visible_step(self, s_h):
        if self.arm == "chain":
            y = torch.as_tensor(s_h * self.half); x = self.m.binarize(self.m.relax_x(y), self.n_h, self.gen, self._off("v"), "v"); return (x / self.half).numpy(), None
        return super().visible_step(s_h)

    # ----- the update: the collapse scout's (biases trainable unless frozen) --------------------------------------------------
    def update(self):
        S = self.S; B = S["batch"]
        xb = self.spins[self.rng.choice(self.spins.shape[0], B, replace=False)]
        if self.arm == "chain":
            yd, _ = self.hidden_step(xb); yf, _ = self.hidden_step(self.x_free); xf, _ = self.visible_step(yf)
        else:
            s_h, o = self.hidden_step(np.concatenate([xb, self.x_free], 0)); yd, yf = s_h[:B], s_h[B:]
            xf, o2 = self.visible_step(yf)
            self._train_energy(o, o2, yf, xf)
        sd = self.m.pair_stats_from_samples(torch.as_tensor(xb * self.half), torch.as_tensor(yd * self.half))
        sf = self.m.pair_stats_from_samples(torch.as_tensor(xf * self.half), torch.as_tensor(yf * self.half))
        m = self.m; s = m.sgn(m.W)
        if self.freeze_bias:
            m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), torch.zeros_like(m.a), torch.zeros_like(m.b), w_max=S["w_max"])
        else:
            sa, sb = m.sgn(m.a), m.sgn(m.b)
            m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), -self.rate * sa * (sd["da2"] - sf["da2"]), -self.rate * sb * (sd["db2"] - sf["db2"]), w_max=S["w_max"])
        self.x_free, self.y_free = xf, yf

    def comparison(self, W=None):
        ch = E.comparison_chain(self.W() if W is None else W, self.m.a.numpy(), self.m.b.numpy(), self.S)
        if self.offsets is not None:
            ch.shift_h = -torch.as_tensor(self.offsets["t_q_h"], dtype=torch.float64) / self.phys.sigma_t_h
            ch.shift_v = -torch.as_tensor(self.offsets["t_q_v"], dtype=torch.float64) / self.phys.sigma_t_v
        return ch

    def _train_energy(self, o, o2, yf, xf):
        """The chip's readings on the training chains at every update: the flip counts, the signed flip-weighted comparator inputs per layer, the bank
        energy (Part AH's curve), the heat, the settling error; one record per update (dense)."""
        B = self.S["batch"]
        ch = self.comparison()
        y_old = self.y_free if self.y_free is not None else yf
        th = heat_terms2(ch, o["z"][B:], y_old, yf, "h", self.phys.sigma_t_h, self.curve)
        tv = heat_terms2(ch, o2["z"], self.x_free, xf, "v", self.phys.sigma_t_v, self.curve)
        rec = dict(sig=float(th["sig"].mean() + tv["sig"].mean()), lin=float(th["lin"].mean() + tv["lin"].mean()), flips=float(th["nflip"].mean() + tv["nflip"].mean()),
                   q_h=float(th["q"].mean()), q_v=float(tv["q"].mean()), u_h=float(th["u"].mean()), u_v=float(tv["u"].mean()),
                   E_clamped=float(o["E_clamped"][B:].mean() + o2["E_clamped"].mean()), E_vdd=float(o["E_vdd"][B:].mean() + o2["E_vdd"].mean()), E_vddc=float(o["E_vddc"][B:].mean() + o2["E_vddc"].mean()),
                   settle=max(o["settle_err"], o2["settle_err"]), seconds=o["seconds"] + o2["seconds"])
        if self.curve is not None:
            rec["E_bank"] = float(th["E_bank"].mean() + tv["E_bank"].mean())
        self.train_log.append(rec)
        acc = getattr(self, "_acc", None)
        if acc is None:
            acc = self._acc = dict(n=0, sig=0.0, lin=0.0, flips=0.0, E_clamped=0.0, E_vdd=0.0, E_vddc=0.0, settle=0.0, seconds=0.0, undecided=0)
        acc["n"] += 1; acc["sig"] += rec["sig"]; acc["lin"] += rec["lin"]; acc["flips"] += rec["flips"]
        acc["E_clamped"] += rec["E_clamped"]; acc["E_vdd"] += rec["E_vdd"]; acc["E_vddc"] += rec["E_vddc"]; acc["settle"] = max(acc["settle"], rec["settle"]); acc["seconds"] += rec["seconds"]

    # ----- the estimators, with samples --------------------------------------------------------------------------------------------
    def chain_reading(self, W, U, V, k, n_chains, n_sweeps, seed_offset=0):
        ch = self.comparison(W)
        gen = torch.Generator().manual_seed(777 + self.seed + seed_offset)
        idx = self.rng.choice(self.spins.shape[0], n_chains, replace=True)
        v0 = torch.as_tensor(self.spins[idx], dtype=torch.float64)
        cs = chain_samples(ch, v0, n_sweeps, gen, n_sweeps // 4)
        if self.curve is not None:
            pass
        out = samples_reading(cs["v"], cs["h"], U, V, cs, self.n_v, self.n_h, k)
        self._last_chain_samples = cs
        return out, idx

    def physical_reading(self, U, V, k, n_chains, n_sweeps, idx, comparator=None):
        n_v, n_h = self.n_v, self.n_h
        v = self.spins[idx].copy(); ch = self.comparison()
        o = self.phys.half_step(v, True, comparator); h = o["dec"]
        burn = n_sweeps // 4; Vs, Hs = [], []; per = {kk: [] for kk in ("lin", "sig", "flips", "q_h", "q_v", "E_bank")}
        E_ = dict(E_clamped=0.0, E_vdd=0.0, E_vddc=0.0, seconds=0.0, settle=0.0)
        for t in range(n_sweeps):
            o = self.phys.half_step(v, True, comparator); h_new = o["dec"]
            th = heat_terms2(ch, o["z"], h, h_new, "h", self.phys.sigma_t_h, self.curve)
            o2 = self.phys.half_step(h_new, False, comparator); v_new = o2["dec"]
            tv = heat_terms2(ch, o2["z"], v, v_new, "v", self.phys.sigma_t_v, self.curve)
            per["lin"].append(th["lin"] + tv["lin"]); per["sig"].append(th["sig"] + tv["sig"]); per["flips"].append(th["nflip"] + tv["nflip"]); per["q_h"].append(th["q"]); per["q_v"].append(tv["q"])
            if self.curve is not None:
                per["E_bank"].append(th["E_bank"] + tv["E_bank"])
            h, v = h_new, v_new
            if t >= burn:
                Vs.append(v.astype(np.int8)); Hs.append(h.astype(np.int8))
            for kk in ("E_clamped", "E_vdd", "E_vddc"):
                E_[kk] += float(o[kk].mean() + o2[kk].mean())
            E_["seconds"] += o["seconds"] + o2["seconds"]; E_["settle"] = max(E_["settle"], o["settle_err"], o2["settle_err"])
        per = {kk: np.array(x) for kk, x in per.items() if len(x)}
        out = samples_reading(np.array(Vs), np.array(Hs), U, V, per, n_v, n_h, k)
        for kk in E_:
            out[f"phys_{kk}"] = E_[kk] / n_sweeps if kk != "settle" else E_[kk]
        out["phys_E_per_sweep_J"] = (E_["E_clamped"] + E_["E_vdd"] + E_["E_vddc"]) / n_sweeps
        self._last_phys_samples = dict(v=np.array(Vs), h=np.array(Hs))
        return out

    def chi_due(self, step):
        if self.chi_steps is not None:
            return step in self.chi_steps
        return step % self.S["chi_every"] == 0 or step == self.steps

    def checkpoint(self, step):
        S = self.S; W = self.W(); U, Sv, Vt = rkm.svd_np(W); V = Vt.T; k = 2
        al = rkm.alignment(U, self.modes, 3)
        Mv, Mh = (np.abs(W).sum(1) + np.abs(self.m.a.numpy()) + S["g_leak"]), (np.abs(W).sum(0) + np.abs(self.m.b.numpy()) + S["g_leak"])
        row = dict(step=step, t=time.time() - self.t0, sv1=float(Sv[0]), sv2=float(Sv[1]), sv_median=float(np.median(Sv)), w_rms=float(W.std()), w_absmax=float(np.abs(W).max()),
                   align_u1=float(al[0].max()), best_mode_u1=int(np.argmax(al[0])), align_u2=float(al[1].max()), mode0_align=float(al[:, 0].max()),
                   M_min_v=float(Mv.min()), M_min_h=float(Mh.min()), M_med_v=float(np.median(Mv)), M_med_h=float(np.median(Mh)),
                   rc_max_over_strobe=float(S["c_node"] / min(Mv.min(), Mh.min()) / (S["strobe"] / S["f_clk"])),
                   bias_norm=float(np.linalg.norm(self.m.a.numpy())), b_absmax_S=float(np.abs(self.m.b.numpy()).max()), a_absmax_S=float(np.abs(self.m.a.numpy()).max()))
        if self.trim:
            # the trim's residual offset: t_q - (v0/2) b / M(t) per trimmed hidden comparator (M includes |b|)
            th = np.asarray(self.offsets["t_q_h"]); res = th - self.half * self.m.b.numpy() / Mh
            row["trim_residual_h_rms_V"] = float(res.std()); row["trim_residual_h_absmax_V"] = float(np.abs(res).max()); row["trim_residual_h_over_sigma_t"] = float(np.sqrt((res ** 2).mean()) / self.phys.sigma_t_h)
        we = self.weff(U, k); row["weff_u1"], row["weff_u2"] = we[0], we[1]
        if self.arm in ("phys_ideal", "phys_latch") and getattr(self, "_acc", None) and self._acc["n"]:
            a = self._acc; n = a["n"]
            row.update(train_sig=a["sig"] / n, train_lin=a["lin"] / n, train_flips=a["flips"] / n, train_E_clamped_J=a["E_clamped"] / n, train_E_vdd_J=a["E_vdd"] / n, train_E_vddc_J=a["E_vddc"] / n,
                       train_settle_err_V=a["settle"], train_seconds=a["seconds"], ng_transients=self.phys.stats["n_transients"], ng_seconds=self.phys.stats["seconds"], ng_undecided=self.phys.stats["undecided"])
            self._acc = None
        if self.chi_due(step):
            rd, idx = self.chain_reading(W, U, V, k, S["chi_chains"], S["chi_sweeps"])
            row.update(rd)
            full = self.arm in ("phys_ideal", "phys_latch") and (step in self.phys_steps or step == self.steps)
            small = self.arm in ("phys_ideal", "phys_latch") and step in self.phys_small_steps and not full
            if full or small:
                t1 = time.time()
                nc, ns = (S["chi_chains"], S["chi_sweeps"]) if full else (S["latch_chi_chains"], S["latch_chi_sweeps"])
                if self.arm == "phys_latch" and full:
                    nc, ns = S["latch_chi_chains"], S["latch_chi_sweeps"]
                idx2 = idx[:nc]
                pr = self.physical_reading(U, V, k, nc, ns, idx2)
                if nc != S["chi_chains"] or ns != S["chi_sweeps"]:
                    cr, _ = self.chain_reading(W, U, V, k, nc, ns, seed_offset=0)       # the chain's reading at the SAME chains and sweeps for the pairing
                    pr.update({f"chain_small_{kk}": vv for kk, vv in cr.items() if not isinstance(vv, list)})
                pr.update(step=step, n_chains=nc, n_sweeps=ns, seconds=time.time() - t1, kind="full" if full else "small")
                self.phys_chi.append(pr)
                row.update({f"phys_{kk}": vv for kk, vv in pr.items() if not isinstance(vv, list) and kk.startswith(("chi", "mabs", "m2", "z_", "bf_", "lin", "sig", "flips", "q_", "E_bank", "phys_"))})
                jdump(self.phys_chi, self.dir / "phys_chi.json")
        self.metrics.append(row); self.W_steps.append(W.copy()); self.W_step_ids.append(step)
        return row

    def save(self):
        super().save()
        if self.train_log:
            keys = sorted({kk for r in self.train_log for kk in r})
            with open(self.dir / "train_log.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
                for r in self.train_log:
                    w.writerow(r)

    def train(self):
        lp = self.dir / "log.txt"
        log(lp, f"start {self.id} dataset {self.dataset} rate {self.rate:.4g} steps {self.steps} comparator {self.phys.comparator} beta {self.S['beta']} bias_frozen {self.freeze_bias} trim '{self.trim}' offsets {self.offsets is not None} mismatch {self.config['mismatch']}")
        r = self.checkpoint(0); log(lp, f"step 0 weff {r['weff_u1']:.3f} chi1 {r.get('chi_u1', float('nan')):.4f} chih1 {r.get('chih_u1', float('nan')):.4f} zwithin {r.get('z_chi_within', float('nan')):.3f}")
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.S["every"] == 0 or step == self.steps or self.chi_due(step):
                r = self.checkpoint(step)
                if step % 100 == 0 or step == self.steps:
                    log(lp, f"step {step} sv1 {r['sv1']:.4g} weff {r['weff_u1']:.3f} al {r['align_u1']:.2f} chi1 {r.get('chi_u1', float('nan')):.4f} chih1 {r.get('chih_u1', float('nan')):.4f} "
                            f"zw {r.get('z_chi_within', float('nan')):.3f} pin {r.get('z_pinned_v_frac', float('nan')):.2f} lin {r.get('lin_mean', float('nan')):.3f} flips {r.get('flips', float('nan')):.2f} "
                            f"pchi1 {r.get('phys_chi_u1', float('nan')):.4f} pzw {r.get('phys_z_chi_within', float('nan')):.3f} tr_flips {r.get('train_flips', float('nan')):.2f} Mmin {min(r['M_min_v'], r['M_min_h']):.2e} "
                            f"ng {self.phys.stats['seconds']:.0f}s {time.time() - self.t0:.0f}s")
                    self.save()
        self.save(); log(lp, f"done {self.id} {time.time() - self.t0:.0f}s ngspice {self.phys.stats['seconds']:.0f}s transients {self.phys.stats['n_transients']} undecided {self.phys.stats['undecided']} aborts {self.phys.stats.get('aborts', 0)}")


# ---------------------------------------------------------------------------------------------------------------------
# the arms of Parts 2 and 3
# ---------------------------------------------------------------------------------------------------------------------
AF_CHI_SCHEDULE = [(100, 2), (300, 5), (1000, 10), (3000, 25), (12000, 50), (20000, 100), (30000, 250)]      # Part AF's (experiments/e4_rkm_mnist_law.py)
P3_STEPS = 2000
P3_PHYS_STEPS = [0, 50, 100, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000]
P3_SMALL_STEPS = list(range(60, 301, 10))
P2_ARMS = {
    # Part 2 (24x8, seed 0, Part AU's setting: beta 0.2, biases frozen, rate 1x, 3000 updates)
    "chain_ctl": dict(arm="chain", offsets=False, mismatch=False, trim=""),
    "chain_mm": dict(arm="chain", offsets=True, mismatch=False, trim=""),
    "chain_mm_trimh": dict(arm="chain", offsets=True, mismatch=False, trim="h"),
    "ideal_mm": dict(arm="phys_ideal", offsets=True, mismatch=False, trim=""),
    "ideal_mm_trimh": dict(arm="phys_ideal", offsets=True, mismatch=False, trim="h"),
    "ideal_mm_trimhv": dict(arm="phys_ideal", offsets=True, mismatch=False, trim="hv"),
    "latch_mm": dict(arm="phys_latch", offsets=True, mismatch=True, trim=""),
    "latch_mm_trimh": dict(arm="phys_latch", offsets=True, mismatch=True, trim="h"),
}


def af_chi_steps(steps):
    out = {0, steps}
    for s in range(1, steps + 1):
        for until, every in AF_CHI_SCHEDULE:
            if s <= until:
                if s % every == 0:
                    out.add(s)
                break
    return out


def make_row(name, seed=0, steps=None, tag="", chi_small_every=None):
    install()
    if name in P2_ARMS:
        spec = P2_ARMS[name]; S = dict(E.SETTING); shape = "24x8"
        off = load_offsets() if spec["offsets"] else None
        mm = dict(draws_h=off["draws_h"], draws_v=off["draws_v"]) if spec["mismatch"] else None
        offsets = dict(t_q_h=off["t_q_h"], t_q_v=off["t_q_v"]) if spec["offsets"] else None
        steps = steps or E.STEPS[shape]
        phys_steps = list(range(0, steps + 1, S["phys_chi_every"])) if spec["arm"] == "phys_ideal" else list(range(0, steps + 1, S["latch_chi_every"]))
        return Row2(spec["arm"], shape, seed, S, steps, tag or name, E.RATE1 * E.RATE_MULT[shape], dataset=None, offsets=offsets, mismatch=mm, trim=spec["trim"],
                    freeze_bias=True, chi_steps=None, phys_steps=phys_steps, part=2)
    if name in ("mnist_ideal", "mnist_chain"):
        S = dict(E.SETTING); S["beta"] = 0.1; S["bank_max"] = 49; S["chi_every"] = 10 ** 9
        from experiments.e4_rkm_detector import EnergyCurve
        curve = EnergyCurve(jload(DETECTOR_CURVE), "sr")
        steps = steps or P3_STEPS
        arm = "phys_ideal" if name == "mnist_ideal" else "chain"
        return Row2(arm, "49x49", seed, S, steps, tag or name, C.SCOUT_RATES["paper"], dataset="mnist7", offsets=None, mismatch=None, trim="", freeze_bias=False,
                    chi_steps=af_chi_steps(steps), phys_steps=[s for s in P3_PHYS_STEPS if s <= steps], phys_small_steps=[s for s in P3_SMALL_STEPS if s <= steps], curve=curve, part=3)
    raise KeyError(name)


def cmd_run(a):
    torch.set_num_threads(1); install()
    rid_tag = a.tag or a.name
    rid = f"{P2_ARMS[a.name]['arm'] if a.name in P2_ARMS else ('phys_ideal' if a.name == 'mnist_ideal' else 'chain')}_{'24x8' if a.name in P2_ARMS else '49x49'}_s{a.seed}_{rid_tag}"
    d = ROOT / "runs" / rid
    if (d / "log.txt").exists() and "done" in open(d / "log.txt").read() and not a.fresh:
        print("exists", rid); return
    if not a.noclaim and not claim(rid):
        print("claimed", rid); return
    r = make_row(a.name, a.seed, a.steps, a.tag)
    r.train()


def cmd_lane(a):
    torch.set_num_threads(1); install()
    for line in open(a.rows):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        name = parts[0]; seed = int(parts[1]) if len(parts) > 1 else 0; steps = int(parts[2]) if len(parts) > 2 else None
        arm = P2_ARMS[name]["arm"] if name in P2_ARMS else ("phys_ideal" if name == "mnist_ideal" else "chain")
        rid = f"{arm}_{'24x8' if name in P2_ARMS else '49x49'}_s{seed}_{name}"
        d = ROOT / "runs" / rid
        if (d / "log.txt").exists() and "done" in open(d / "log.txt").read():
            continue
        if not claim(rid):
            continue
        print(utcnow(), "lane starts", rid, flush=True)
        make_row(name, seed, steps).train()


def cmd_bench(a):
    """The per-update and per-estimator cost of the Part 3 row (the ideal arm at (49, 49) with bank_max 49) and of the mismatched latch bank."""
    torch.set_num_threads(1); install()
    out = {}
    r = make_row("mnist_ideal", 0, 20, tag="bench")
    t0 = time.time(); r.update(); r.update(); dt = (time.time() - t0) / 2
    U, Sv, Vt = rkm.svd_np(r.W()); t1 = time.time(); r.physical_reading(U, Vt.T, 2, 32, 20, np.arange(32)); dt2 = (time.time() - t1) / 20
    out["mnist_ideal"] = dict(update_s=dt, phys_sweep_s=dt2, est_full_phys_est_s=dt2 * E.SETTING["chi_sweeps"], est_small_phys_est_s=dt2 * E.SETTING["latch_chi_sweeps"],
                              est_train_h=dt * P3_STEPS / 3600)
    print(json.dumps(out, indent=1), flush=True)
    jdump(out, ROOT / "bench.json")


# ---------------------------------------------------------------------------------------------------------------------
# declaration, coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists; amend instead"); return
    dec = jload(Path(a.file)) if a.file else {}
    dec.update(declared_at=utcnow(), task="clln-e4-rkm-physical-2", base_commit=os.popen("git rev-parse --short HEAD").read().strip(), amendments=[])
    ROOT.mkdir(parents=True, exist_ok=True); jdump(dec, p); print("declared", p, dec["declared_at"])


def cmd_amend(a):
    p = ROOT / "declared.json"; dec = jload(p)
    dec.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note)); jdump(dec, p); print("amended", len(dec["amendments"]))


def cmd_coord(a):
    jdump(dict(agent="clln_edges_rkm_physical_2", task="clln-edges E4 (task clln-e4-rkm-physical-2): Part AU's corrections on the thread's sizes, the latch's real offsets in the loop, binarized MNIST on the circuit; two single-thread lanes on cores 2 and 5, CPU only",
               proc_pattern="e4_rkm_physical_2", updated=utcnow(), using=dict(cpu_cores=2, gpu_procs=0, gpu_note="none"), granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[],
               marginal_utility="low: two lanes on cores 2 and 5 (the RKM priority suspends the pace rules for this scout); yields by SIGSTOP on request"), COORD)
    print("coord refreshed")


def cmd_status(a):
    for d in sorted((ROOT / "runs").glob("*")):
        lp = d / "log.txt"
        if lp.exists():
            lines = open(lp).read().strip().splitlines(); print(d.name, "|", lines[-1][:170])


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("declare"); s.add_argument("--file"); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("note"); s.set_defaults(f=cmd_amend)
    s = sub.add_parser("offsets"); s.add_argument("--bracket", type=float, default=0.5); s.set_defaults(f=cmd_offsets)
    s = sub.add_parser("bench"); s.set_defaults(f=cmd_bench)
    s = sub.add_parser("part1"); s.add_argument("--parts", nargs="*"); s.add_argument("--ids", nargs="*"); s.add_argument("--max-n", type=int); s.add_argument("--reverse", action="store_true"); s.add_argument("--fresh", action="store_true"); s.set_defaults(f=cmd_part1)
    s = sub.add_parser("run"); s.add_argument("--name", required=True); s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--tag", default="")
    s.add_argument("--fresh", action="store_true"); s.add_argument("--noclaim", action="store_true"); s.set_defaults(f=cmd_run)
    s = sub.add_parser("lane"); s.add_argument("--rows", required=True); s.set_defaults(f=cmd_lane)
    s = sub.add_parser("coord"); s.set_defaults(f=cmd_coord)
    s = sub.add_parser("status"); s.set_defaults(f=cmd_status)
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
