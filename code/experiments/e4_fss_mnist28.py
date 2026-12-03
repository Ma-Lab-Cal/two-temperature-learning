"""Task clln-e4-fss-mnist28: the off-diagonal (swap) test of the per-layer finite-size laws on REAL data (RESEARCH_PLAN.md 13.1, the RKM
thread; the finite-size note's section 8.2 item 2). Everything but the shapes and the reading is the off-diagonal driver's
(experiments/e4_rkm_offdiag.py, Part Q) on the collapse scout's binarized MNIST loader (experiments/e4_rkm_collapse.py, `mnist28` as the
Bachtis scout used it: N_v 784, 600 images per class, threshold 0.5), installed under this task's root.

The question. Every swap test of the per-layer laws (Part Q at (500, 2000) and (2000, 500), Part U, Part AA) is on planted two-mode data;
the real-data rows (Part O's binarized MNIST at N_v 49 and 196, Part P's mnist28 at N_h = N_v) never swapped the layers. Here binarized
MNIST 28x28 (N_v 784) at N_h 196 and N_h 3136 (the layer ratio 4 both ways), three realizations per shape and machine (the pilot at seed 0
plus two first-transition rows, as Part Q counted them), the circuit and the ordinary RBM at the matched init: both layers' first-transition
peaks (the full chi along u1 and the connected within-well chiabs, visible and hidden), their positions in w_eff, the swap ratios with
standard errors, the layer split m_h / m_v and chi_h / chi_v at the peak, and the data mode the first transition follows.

What is new over the off-diagonal driver (everything else is imported):
  shapes     SHAPES: m28_h196 = (mnist28, 196), m28_h3136 = (mnist28, 3136); the pilot lengths and cadences per shape and arm
  schedule   `schedule` reads this task's mnist28 pilots (the off-diagonal driver's globs planted sets only)
  analysis   `analyze`: per shape and machine the visible and hidden peaks (full and connected) with the geometric mean and the log
             standard error, the swap ratios (N_h 3136 over N_h 196) against the declared predictions, the layer split at the peak, the
             slaving identity, Part Q's planted pair beside; `figures`: the swap test on real data beside Part Q's planted one, the rises
  data       `data`: the mnist28 set rebuilt under this root and checked against the Bachtis scout's data report

Commands (results under results/e4_fss_mnist28/):
  data | bench | pilot --shape S --arm A | schedule | declare | amend | run --shape S --arm A --seed k | queue | analyze | figures | coord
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
from experiments import e4_rkm_offdiag as O  # noqa: E402

EXP = "e4_fss_mnist28"
ROOT = results_dir(EXP)
OFFDIAG_ROOT = results_dir("e4_rkm_offdiag")
BACHTIS_ROOT = results_dir("e4_rkm_bachtis")
MNISTLAW_ROOT = results_dir("e4_rkm_mnist_law")
COORD = Path("coord/clln_edges_fss_mnist28_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

DATASET = "mnist28"
N_V = 784
SHAPES = {"m28_h196": (DATASET, 196), "m28_h3136": (DATASET, 3136)}
SIZES = {DATASET: [196, 3136]}
ARMS = C.ARMS
# the pilot lengths and chi cadences per (shape, arm), read from the landed mnist28 diagonal (Part P: the circuit's mean departs at 260
# updates, peaks at 390 and its window ends at 520; the RBM 120 / 185 / 260) scaled by Part AF's shape dependence of the departure time at
# a fixed N_v (0.66x the diagonal's at N_h / N_v = 4, 1.4x at 1/4): the circuit at N_h 3136 about 170 / 260 / 350, at N_h 196 about
# 360 / 550 / 730; the RBM about 80 / 125 / 170 and 170 / 260 / 350. SVD every 10; chi every 10 on the circuit (Part P's cadence, 20 to
# 22 points in the rise on the diagonal), every 5 through the RBM's rise then 10.
PILOT_STEPS = {("m28_h3136", "paper"): 800, ("m28_h196", "paper"): 1200, ("m28_h3136", "rbm_pcd"): 500, ("m28_h196", "rbm_pcd"): 700}
PILOT_SCHEDULE = {("m28_h3136", "paper"): [(800, 10)], ("m28_h196", "paper"): [(1200, 10)],
                  ("m28_h3136", "rbm_pcd"): [(300, 5), (500, 10)], ("m28_h196", "rbm_pcd"): [(500, 5), (700, 10)]}
_ORIG = {}


def install():
    """Install the off-diagonal driver's machinery (which installs the Bachtis and collapse drivers'), then move every root, the
    coordination file and the shape tables to this task's (never at import: the test modules share one process)."""
    if _ORIG:
        return
    O.install()
    _ORIG.update(O_ROOT=O.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, O_COORD=O.COORD, SHAPES=O.SHAPES, SIZES=O.SIZES,
                 PILOT_STEPS=O.PILOT_STEPS, PILOT_SCHEDULE=O.PILOT_SCHEDULE)
    O.ROOT = ROOT; B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; O.COORD = COORD
    O.SHAPES = SHAPES; O.SIZES = SIZES; O.PILOT_STEPS = PILOT_STEPS; O.PILOT_SCHEDULE = PILOT_SCHEDULE


def restore():
    if not _ORIG:
        return
    O.ROOT = _ORIG["O_ROOT"]; B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; O.COORD = _ORIG["O_COORD"]
    O.SHAPES = _ORIG["SHAPES"]; O.SIZES = _ORIG["SIZES"]; O.PILOT_STEPS = _ORIG["PILOT_STEPS"]; O.PILOT_SCHEDULE = _ORIG["PILOT_SCHEDULE"]
    _ORIG.clear()
    O.restore()


def harmonic_mean(n_v, n_h):
    return 2.0 * n_v * n_h / (n_v + n_h)


# ---------------------------------------------------------------------------------------------------------------------
# commands: data, bench, pilot, schedule, run, queue (the off-diagonal driver's where they apply)
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    """The mnist28 set rebuilt under this root by the collapse scout's loader (the same draw, threshold and seed) and checked against the
    Bachtis scout's data report: the spectrum, the mean mode's strength, the fraction of on pixels."""
    D = C.get_data(DATASET); S = D["spins"]; n_v = S.shape[1]
    mean_dir = D["mean"] / np.linalg.norm(D["mean"]); ce = D["cov_eig"]
    row = dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(S.mean(0)).mean()),
               mean_norm_over_sqrt_nv=float(np.linalg.norm(D["mean"]) / math.sqrt(n_v)),
               cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)), eig_over_nv=[float(ce[i] / n_v) for i in range(base.K_MODES)],
               chi_data_nv=[float(mean_dir @ np.cov(S.T) @ mean_dir)] + [float(ce[b]) for b in range(base.K_MODES)],
               mean_vs_cov_modes=np.abs(mean_dir @ D["cov_modes"][:, :base.K_MODES + 1]).tolist(),
               mean_mode_ipr=float((mean_dir ** 4).sum()), mean_mode_n_ipr=float(n_v * (mean_dir ** 4).sum()),
               label_counts=np.bincount(D["labels"]).tolist() if "labels" in D else None, threshold=C.MNIST_THRESHOLD)
    rep = {DATASET: row}
    bp = BACHTIS_ROOT / "data" / "data_report.json"
    if bp.exists():
        bd = jload(bp).get(DATASET, {})
        rep["_check"] = dict(bachtis_top3=bd.get("cov_eig_top8", [])[:3], here_top3=row["cov_eig_top8"][:3], bachtis_frac_on=bd.get("frac_on"), here_frac_on=row["frac_on"],
                             equal=bool(np.allclose(bd.get("cov_eig_top8", [])[:3], row["cov_eig_top8"][:3], rtol=1e-9)) if bd else None)
    jdump(rep, ROOT / "data" / "data_report.json"); print(json.dumps(rep, indent=1))


def cmd_bench(a):
    O.cmd_bench(a)


def cmd_pilot(a):
    O.cmd_pilot(a)


def cmd_schedule(a):
    """The ft schedules from this task's finished mnist28 pilots (pilots/schedule.json, keys `mnist28_<arm>_nh<nh>_ft`); idempotent."""
    sp = O.schedule_path(); out = jload(sp) if sp.exists() else {}
    for p in sorted((ROOT / "pilots").glob(f"{DATASET}_*_nh*.json")):
        r = jload(p)
        if not r.get("peak_first") or "_" in p.stem.split("_nh")[1]:
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ft"
        sch = O.ft_schedule_from_pilot(r["peak_first"], r["departures"], r["steps"]); sch["pilot"] = p.name
        sch["note"] = "first-transition row: the pilot's window with the dense cadence through the rise (e4_rkm_offdiag.ft_schedule_from_pilot)"
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, sp)


def cmd_run(a):
    """The off-diagonal driver's run, after writing the ft schedule from this shape's pilot when it is missing (the lanes' `schedule` line
    is idempotent and shared by every chain; on 2026-10-29 lane 8's copy of it was skipped by a content claim lane 7 held, so its three
    ft rows exited with code 3 and were relaunched)."""
    ds, nh = O.shape_of(a.shape); key = f"{ds}_{a.arm}_nh{nh}" + (f"_{a.tag}" if a.tag else "")
    if a.tag and not (O.schedule_path().exists() and key in jload(O.schedule_path())):
        cmd_schedule(a)
    O.cmd_run(a)


def cmd_queue(a):
    """The lane's lines in the declared order: the circuit's N_h 3136 rows first (pilot, schedule, two ft rows), then the circuit at N_h 196,
    then the RBM at both shapes."""
    rows = []
    for arm in ("paper", "rbm_pcd"):
        for shape in ("m28_h3136", "m28_h196"):
            rows.append(f"pilot --shape {shape} --arm {arm}"); rows.append("schedule")
            for s in (1, 2):
                rows.append(f"run --shape {shape} --arm {arm} --seed {s} --tag ft")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def real_data_constants():
    """The per-layer constants read from the landed real-data rows before any row here: Part AF's circuit rows (results/e4_rkm_mnist_law,
    the collapse scout's rate, chi every 2 through the mean mode's transition) at (49, 196), (196, 784) first (the brief's reading), the
    other four shapes beside, and Part P's mnist28 diagonal (the Bachtis scout, this task's rate and estimator). Each row's first-onset
    window from its analysis record; the peaks from its metrics (N_v chi along u1, N_h chi^h along v1, the connected forms)."""
    import csv
    an = jload(MNISTLAW_ROOT / "analysis.json"); per = {}
    for k, r in sorted(an["rows"].items()):
        if r["arm"] != "paper":
            continue
        o = r["onsets"][0]; rd = MNISTLAW_ROOT / "runs" / k
        if not (rd / "metrics.csv").exists():
            continue
        rows = list(csv.DictReader(open(rd / "metrics.csv")))
        M = {c: np.array([float(x[c]) if x[c] not in ("", None) else np.nan for x in rows]) for c in rows[0]}
        st = M["step"]; w0, w1 = o["chi_peak_window"]; sel = (st >= w0) & (st <= w1)
        chi = np.where(sel, M["chi_u1"] * r["n_v"], np.nan); chih = np.where(sel, M["chih_u1"] * r["nh"], np.nan)
        chiabs = np.where(sel, M["chiabs_u1"] * r["n_v"], np.nan); chiabsh = np.where(sel, M["chiabsh_u1"] * r["nh"], np.nan)
        i = int(np.nanargmax(chi))
        per.setdefault((r["n_v"], r["nh"]), []).append(dict(seed=r["seed"], chi_v=float(chi[i]), chi_h=float(np.nanmax(chih)), chiabs_v=float(np.nanmax(chiabs)), chiabs_h=float(np.nanmax(chiabsh)),
                                                           mh_over_mv=float(M["mabsh_u1"][i] / M["mabs_u1"][i]) if M["mabs_u1"][i] > 0 else None, chih_over_chi=float(chih[i] / chi[i]),
                                                           w_at_peak=float(M["weff_u1"][i]), step_at_peak=int(st[i])))
    out = {}
    for (nv, nh), rs in sorted(per.items()):
        g = {q: float(np.exp(np.mean([math.log(x[q]) for x in rs]))) for q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h")}
        out[f"({nv}, {nh})"] = dict(n_v=nv, nh=nh, ratio=nh / nv, n=len(rs), **g, c_v=g["chi_v"] / math.sqrt(nv), c_h=g["chi_h"] / math.sqrt(nh),
                                    c_abs_v=g["chiabs_v"] / math.sqrt(nv), c_abs_h=g["chiabs_h"] / math.sqrt(nh),
                                    mh_over_mv=float(np.mean([x["mh_over_mv"] for x in rs if x["mh_over_mv"]])), chih_over_chi=float(np.mean([x["chih_over_chi"] for x in rs])),
                                    w_at_peak=float(np.mean([x["w_at_peak"] for x in rs])), step_at_peak=float(np.mean([x["step_at_peak"] for x in rs])), per_seed=rs,
                                    source="Part AF results/e4_rkm_mnist_law/runs (circuit, the collapse scout's rate 1.275e-5, chi every 2 to 100 updates then 5)")
    # Part P's mnist28 diagonal at this task's rate and estimator
    ft = jload(BACHTIS_ROOT / "first_transition.json")["table"]
    for arm in ARMS:
        e = ft.get(f"mnist28_{arm}_nh784")
        if e:
            out[f"(784, 784) {arm}"] = dict(n_v=784, nh=784, ratio=1.0, n=e["n_resolved"], chi_v=e["gmean_resolved"], chi_h=e["chih_peak_resolved_mean"], chiabs_v=e["chiabs_peak_resolved_mean"],
                                           c_v=e["gmean_resolved"] / 28.0, c_h=e["chih_peak_resolved_mean"] / 28.0, c_abs_v=e["chiabs_peak_resolved_mean"] / 28.0, w_at_peak=e["w_at_peak_resolved_mean"],
                                           source="Part P results/e4_rkm_bachtis/first_transition.json (this task's rate 1.275e-6 / 1.59e-5, the Bachtis estimator)")
    return out


def cmd_declare(a):
    consts = real_data_constants()
    c_abs = float(np.exp(np.mean([math.log(consts[k][q]) for k in ("(49, 196)", "(196, 784)") for q in ("c_abs_v", "c_abs_h")])))
    c_abs_all = float(np.exp(np.mean([math.log(consts[k][q]) for k in consts if "paper" not in k and "rbm" not in k for q in ("c_abs_v", "c_abs_h")])))
    c_full_brief = float(np.exp(np.mean([math.log(consts[k]["c_v"]) for k in ("(49, 196)", "(196, 784)")])))
    c_full_r4 = float(np.exp(np.mean([math.log(consts[k][q]) for k, q in (("(49, 196)", "c_v"), ("(196, 784)", "c_v"), ("(49, 196)", "c_h"), ("(196, 784)", "c_h"))])))
    c_full_r14 = float(np.exp(np.mean([math.log(consts["(196, 49)"][q]) for q in ("c_v", "c_h")])))
    hm = {s: harmonic_mean(N_V, nh) for s, (_, nh) in SHAPES.items()}
    rbm_c = consts.get("(784, 784) rbm_pcd", {}).get("c_v", 1.15); rbm_c_abs = consts.get("(784, 784) rbm_pcd", {}).get("c_abs_v", 0.27)
    offd = jload(OFFDIAG_ROOT / "first_transition.json") if (OFFDIAG_ROOT / "first_transition.json").exists() else {}
    fits = {arm: offd.get("fits", {}).get(arm, {}).get("bachtis_plus_all") for arm in ARMS}
    hfits = {arm: offd.get("fits", {}).get(arm, {}).get("hidden_bachtis_plus_all") for arm in ARMS}
    d = dict(
        declared_at=utcnow(), task="clln-e4-fss-mnist28",
        base="the off-diagonal driver's declaration results/e4_rkm_offdiag/declared.json (Part Q) with its amendments for every clause not restated here (the machines, the rate 0.1x the collapse scout's sized rates, the RBM's matched init sigma0 = 0.632 / (sqrt(N_v) + sqrt(N_h)), the observables, the first-transition estimator first_window / peak_first, the ft rows' cadence from the shape's own pilot, the under-resolved flag); the data the Bachtis scout's mnist28 (results/e4_rkm_bachtis/declared.json: binarized MNIST 28x28, 600 per class, threshold 0.5, numpy default_rng(4242)), rebuilt here and checked against its spectrum",
        question="do the per-layer finite-size laws of the first transition (the circuit: each layer's peak follows its OWN size; the ordinary RBM: both layers follow the harmonic mean 2 N_v N_h / (N_v + N_h)) hold on real data with the layers swapped, or were they a property of the planted two-mode sets",
        shapes={k: dict(dataset=v[0], n_v=N_V, nh=v[1], ratio_nh_over_nv=v[1] / N_V, N_bachtis=math.sqrt(N_V * v[1]), harmonic_mean=hm[k]) for k, v in SHAPES.items()},
        rows="per shape and machine the pilot at seed 0 (PILOT_STEPS, PILOT_SCHEDULE: SVD every 10, chi every 10 on the circuit, every 5 through the RBM's rise) and two first-transition rows (seeds 1, 2, tag ft) at the cadence and budget the pilot implies (e4_rkm_offdiag.ft_schedule_from_pilot); 12 rows, three realizations per shape and machine; the circuit's N_h 3136 rows first",
        estimator="Part Q's: the first transition's window along u1 from the point where u1 aligns with the mode that departs first (the mean on MNIST, Part AF) to the first collapse of chi after its first prominent peak; inside it the peak of N_v chi along u1 (full), of the connected chiabs, of N_h chi^h along v1 and of the connected chiabsh; the w_eff at each; m_h / m_v (mabsh / mabs) and chi^h / chi at the visible peak's checkpoint; a realization whose half-rise point is its peak point is under-resolved and left out of the means",
        constants_read_before_the_rows=dict(
            rows=consts,
            reading=["Part AF's (49, 196) and (196, 784) rows first (the brief): the CONNECTED peaks follow each layer's own size with one constant, c_abs = chiabs / sqrt(N_layer) = {:.3f} (visible and hidden, both shapes; {:.3f} over all six Part AF shapes; Part P's mnist28 diagonal 0.279), the real-data analogue of the planted training-protocol constant 0.245 (Part U) and under the static 0.32".format(c_abs, c_abs_all),
                     "the FULL chi's constant is not one number on real data: chi / sqrt(N_layer) reads {:.2f} (both layers) on the two ratio-4 shapes, {:.2f} on the ratio-1/4 shape (196, 49), 0.95 on the diagonal (196, 196) and 1.05 on Part P's (784, 784): the full peak carries the hopping term (chains in both wells at the peak), which grows with the hidden-over-visible ratio; the brief's single constant read on (49, 196) and (196, 784) alone is {:.2f}".format(c_full_r4, c_full_r14, c_full_brief),
                     "chi^h / chi at the visible peak reads sqrt(N_h / N_v) on Part AF's rows (0.47, 0.96, 1.99, 4.38 at ratios 1/4, 1, 4, 16) and on Part Q's (2.06, 0.48 at 4, 1/4)",
                     "the first transition follows the mean mode on every landed MNIST row (first_mode 0; Part AF)"]),
        predictions=dict(
            circuit=dict(
                law="each layer's first-transition peak follows its OWN size (Part U's per-layer variable N_v (1 + x / rho) / (1 + rho) at rho = sqrt(x) is N_v for the visible layer and N_h for the hidden one), so between the two shapes (N_v fixed at 784, N_h 196 to 3136) the visible peaks are equal and the hidden peaks differ by sqrt(3136 / 196) = 4",
                connected_visible=dict(peak_each_shape=c_abs * math.sqrt(N_V), ratio_3136_over_196=1.0, band=[0.87, 1.15], note="the brief's clause (equal within 15 percent) on the protocol-robust observable; the constant from (49, 196) and (196, 784)"),
                connected_hidden=dict(peak_h196=c_abs * math.sqrt(196), peak_h3136=c_abs * math.sqrt(3136), ratio_3136_over_196=4.0, band=[3.0, 5.0], note="the brief's clause (4 within 25 percent)"),
                full_visible=dict(peak_h196_shape_resolved=c_full_r14 * math.sqrt(N_V), peak_h3136_shape_resolved=c_full_r4 * math.sqrt(N_V), peak_each_shape_single_constant=c_full_brief * math.sqrt(N_V),
                                  ratio_3136_over_196_shape_resolved=c_full_r4 / c_full_r14, ratio_from_part_q_fit=float(16 ** fits["paper"]["beta_nh"]) if fits["paper"] else 1.32, ratio_part_q_planted_pair=0.85 / 0.70,
                                  ratio_single_constant=1.0, band_own_size=[1.0, 1.9], n_based_laws=2.0,
                                  note="own size to first order; the known second-order N_h dependence of the FULL peak (Part Q's global fit N_h^0.10 gives 1.32 over a factor 16; the planted pair's constants 0.85 / 0.70 give 1.21; Part AF's real-data constants 1.78) puts the ratio in 1.0 to 1.9, under the N-based laws' 2.0 (sqrt(N_v N_h) and the harmonic mean both grow by 4 between the shapes, their square roots by 2); the brief's 15 percent clause on the full peak is predicted to fail on the real-data constants and is reported beside"),
                full_hidden=dict(peak_h196=c_full_r14 * math.sqrt(196), peak_h3136=c_full_r4 * math.sqrt(3136), ratio_3136_over_196_own_size=4.0, ratio_shape_resolved=4.0 * c_full_r4 / c_full_r14,
                                 ratio_from_part_q_fit=float(16 ** hfits["paper"]["beta_nh"]) if hfits["paper"] else 5.4, band=[3.0, 7.5], n_based_laws=2.0,
                                 note="the decisive quantity, as in Part Q: own size gives 4 (the shape-resolved constants 7.1, the global hidden fit N_h^0.61 5.4), every N-based law 2; log(4 / 2) = 0.69 against a realization log-spread of 0.05 to 0.10"),
                split=dict(chih_over_chi_h196=0.5, chih_over_chi_h3136=2.0, rule="sqrt(N_h / N_v) (Part AF 0.47 / 1.99 / 4.38 at 1/4 / 4 / 16; Part Q 0.48 / 2.06)", band_rel=0.2,
                           mh_over_mv_h196=4 ** 0.25, mh_over_mv_h3136=4 ** -0.25, mh_rule="(N_v / N_h)^(1/4) from the slaving identity chi_h / chi_v = (N_h / N_v) K^2 with K = m_h / m_v (Part AC: within 4 percent on every landed shape at this rate: K 1.39 and 0.72 on Part Q's pair)",
                           mh_alternative="Part AF's rows at the 10x rate read m_h / m_v 2.67 / 0.36 / 0.13 at ratios 1/4 / 4 / 16, about (N_v / N_h)^0.7: if the training rate sets the magnetization split the rows here (at 0.1x) read the (N_v / N_h)^(1/4) rule"),
                position=dict(w_eff_at_peak=[1.10, 1.16], tau_peak=[19, 23], first_mode=0, note="the peak's coupling and the sampler's tau do not depend on the shape (Part Q: 1.12, 20 to 22 sweeps; Part P mnist28 1.116, 20.9; Part AF 1.12 to 1.18)")),
            rbm=dict(
                law="both layers' peaks follow the harmonic mean 2 N_v N_h / (N_v + N_h) (Part U's per-layer variable at rho = x), which grows by 4.0 between the shapes (313.6 to 1254.4), so the visible AND the hidden peak grow by 2.0; Bachtis's sqrt(N_v N_h) grows by the same 4.0 here (N_v fixed), so the RBM rows cannot separate the harmonic mean from sqrt(N_v N_h) and are read against the circuit's own-size split (visible 1, hidden 4)",
                full_visible=dict(peak_h196=rbm_c * math.sqrt(hm["m28_h196"]), peak_h3136=rbm_c * math.sqrt(hm["m28_h3136"]), ratio_3136_over_196=2.0, ratio_from_part_q_fit=float(16 ** fits["rbm_pcd"]["beta_nh"]) if fits["rbm_pcd"] else 1.8, band=[1.5, 2.5], own_size_alternative=1.0),
                full_hidden=dict(peak_h196=rbm_c * math.sqrt(hm["m28_h196"]), peak_h3136=rbm_c * math.sqrt(hm["m28_h3136"]), ratio_3136_over_196=2.0, ratio_from_part_q_fit=float(16 ** hfits["rbm_pcd"]["beta_nh"]) if hfits["rbm_pcd"] else 1.95, band=[1.5, 2.5], own_size_alternative=4.0),
                connected=dict(constant=rbm_c_abs, ratio_3136_over_196_both_layers=2.0, band=[1.5, 2.5]),
                split=dict(chih_over_chi_h196=0.83, chih_over_chi_h3136=1.20, rule="Part Q's RBM split swapped (0.83 at ratio 1/4, 1.20 at 4: the local susceptibilities, (N_h / N_v)^0.13)", band_rel=0.2,
                           mh_over_mv_h196=math.sqrt(0.83 * 4), mh_over_mv_h3136=math.sqrt(1.20 / 4), mh_rule="the slaving identity with the split above"),
                position=dict(w_eff_at_peak=[1.12, 1.20], tau_peak=[19, 23], first_mode=0)),
            geometric_mean="sqrt(peak_v peak_h) grows by 2.0 between the shapes under EVERY law here (own size: sqrt(1 x 4); the harmonic mean and sqrt(N_v N_h): sqrt(2 x 2)), so the geometric mean is not a test on a fixed-N_v pair; the LAYER SPLIT of the growth is (the brief's 'geometric mean follows the harmonic mean, equal on the two shapes' holds for a swapped pair (a, b) / (b, a), not for this pair, which fixes N_v: stated here before any row)",
            alternatives=["(A) the real data's sparse mean mode changes the constants but not the laws: the connected ratios 1.0 / 4.0 (circuit) and 2.0 / 2.0 (RBM) hold inside their bands while the full peaks' constants differ from the planted ones (expected: the full visible constant 0.63 to 1.12 against the planted 0.70 to 0.85)",
                          "(B) the laws themselves fail on real data: the circuit's hidden ratio reads 2 (the layers follow a common N) or its visible ratio reads 2; the RBM's split reads own-size (1 / 4)",
                          "(C) the first transition does not follow the mean mode on one of the shapes (first_mode not 0), in which case the estimator's window is the wrong one and the row is read on the mode it follows, stated"],
            decision="the circuit's connected hidden ratio inside 3.0 to 5.0 with the connected visible ratio inside 0.87 to 1.15 is the own-size law on real data (the swap test met); a hidden ratio inside 1.6 to 2.5 is an N-based law; the RBM's two ratios inside 1.5 to 2.5 is the harmonic-mean law's split (its visible ratio inside 0.87 to 1.15 with the hidden inside 3.0 to 5.0 would be own-size on the RBM, against Part Q); each ratio read against its standard error (three realizations per shape, a log-spread of 0.05 to 0.10 expected: the standard error of a ratio about 0.06 to 0.08)"),
        compute=dict(lanes="CPU only, single-thread torch; ONE lane on logical core 14 (taskset -c 14) until coordinator frees a second on core 7 or 8; nothing on the GPU; nothing on cores 9 to 11, 25 to 27, 17, 18, 0, 2 to 6, 15, 16, 22 to 24, 28, 29, 12, 13",
                     order="the circuit at N_h 3136 (pilot, schedule, ft seeds 1 and 2), the circuit at N_h 196, the RBM at N_h 3136, the RBM at N_h 196; the analysis after each shape",
                     budget="bench.json (this root) per shape and arm; the brief's estimate about 12 lane-hours (a circuit first-transition row at N_h 3136 about 1.4 h, at N_h 196 minutes, the RBM a fifth)",
                     cut_order=["the RBM's N_h 196 seed 2", "the RBM's N_h 3136 seed 2", "the circuit's N_h 196 seed 2", "the circuit's N_h 3136 seed 2"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")
    print(json.dumps({k: v for k, v in d["predictions"].items() if k in ("circuit", "rbm")}, indent=1, default=str)[:6000])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def layer_reading(r):
    """Both layers' peaks inside the first transition's window of a realization from `O.my_realizations` (its `_curve` is curves_of's u1 with
    the `_first` keys): the full and connected peaks with their w_eff and step, the layer split at the visible peak's checkpoint, the
    slaving identity."""
    c = r["_curve"]; pf = r["peak_first"]
    if not pf:
        return None
    y = c["chi_first"]; fin = np.isfinite(y)
    i = int(np.nanargmax(y))
    out = dict(chi_v=float(y[i]), w_v=float(c["w"][i]), step_v=int(c["step"][i]), align_v=float(c["align"][i]), first_mode=int(c["first_mode"]), n_window=int(c["n_first"]))
    ya = c["chiabs_first"]; ia = int(np.nanargmax(ya)); out.update(chiabs_v=float(ya[ia]), w_abs_v=float(c["w"][ia]), step_abs_v=int(c["step"][ia]))
    if "chih_first" in c:
        yh = c["chih_first"]; ih = int(np.nanargmax(yh)); out.update(chi_h=float(yh[ih]), w_h=float(c["w"][ih]), step_h=int(c["step"][ih]))
        yah = c["chiabsh_first"]; iah = int(np.nanargmax(yah)); out.update(chiabs_h=float(yah[iah]), w_abs_h=float(c["w"][iah]), step_abs_h=int(c["step"][iah]))
        # the stored mabs columns are projections onto UNIT vectors divided by the layer's spin count (m = u . x / N_v, v . y / N_h), so the
        # per-spin magnetization ratio of Part AC's slaving identity (K_loc = m_h / m_v per spin) is mabsh / mabs times sqrt(N_h / N_v)
        mv, mh = float(c["mabs"][i]), float(c["mabsh"][i]); x = r["nh"] / r["n_v"]
        K = (mh / mv) * math.sqrt(x) if mv > 0 else None
        out.update(chih_over_chi_at_peak=float(c["chih"][i] / c["chi"][i]), mh_over_mv_at_peak=K, mh_over_mv_stored_columns=(mh / mv) if mv > 0 else None,
                   chiabsh_over_chiabs_at_peak=float(c["chiabsh"][i] / c["chiabs"][i]) if c["chiabs"][i] > 0 else None,
                   slaving_lhs=float(c["chih"][i] / c["chi"][i]), slaving_rhs=x * K ** 2 if K else None)
    out.update(tau_v=pf["tau_peak"], tau_h=pf.get("tauh_peak"), n_points_in_rise=pf["n_points_in_rise"], w_half=pf["w_half"], under_resolved=O.under_resolved(pf), seconds=r["seconds"], steps=r["steps"])
    return out


def ratio_of(sa, sb, label=""):
    """The ratio of two `gstats` geometric means (b over a) with the log standard error propagated and the 16 to 84 band."""
    if not sa or not sb:
        return None
    la, lb = math.log(sa["gmean"]), math.log(sb["gmean"]); se = math.sqrt((sa["log_se"] or 0) ** 2 + (sb["log_se"] or 0) ** 2)
    return dict(label=label, a=sa["gmean"], b=sb["gmean"], ratio=math.exp(lb - la), log_ratio=lb - la, log_se=se, ratio_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)], n_a=sa["n"], n_b=sb["n"])


def part_q_pair():
    """Part Q's planted swap pair in the same form (the landed first_transition.json): per machine the two shapes' visible and hidden peaks."""
    p = OFFDIAG_ROOT / "first_transition.json"
    if not p.exists():
        return {}
    t = jload(p)["table"]; out = {}
    for arm in ARMS:
        for key, nv, nh in (("planted500_%s_nh2000", 500, 2000), ("planted2000_%s_nh500", 2000, 500)):
            e = t.get(key % arm)
            if e and e.get("chi_peak"):
                out[f"{arm} ({nv}, {nh})"] = dict(arm=arm, n_v=nv, nh=nh, chi_v=e["chi_peak"]["gmean"], chi_v_log_se=e["chi_peak"]["log_se"], chi_h=e["chih_peak_mean"], chiabs_v=e["chiabs_peak_mean"],
                                                   chih_over_chi=e["chih_over_chi"], w_at_peak=e["w_at_peak_mean"], tau=e["tau_peak_mean"], n=e["chi_peak"]["n"], values=e["chi_peak"]["values"])
    return out


def assign_sources(mine):
    """Amendment 3: a dense re-run (tag ftd, chi at every update through the top) of a seed whose cadence-5 row is UNDER-RESOLVED is that
    seed's realization (source ftd) and the under-resolved row stays excluded; a dense re-run of a seed whose cadence-5 row is resolved is a
    CADENCE CHECK (source cadence_check), reported beside the row and outside the means. Returns the list with `source` set and the checks."""
    by = {}
    for r in mine:
        tag = "ftd" if r["id"].endswith("_ftd") else ("pilot" if "_pilot" in r["id"] else "ft")
        r["source"] = tag; by.setdefault((r["dataset"], r["arm"], r["nh"], r["seed"]), {})[tag] = r
    checks = []
    for key, d in by.items():
        if "ftd" in d and "ft" in d and d["ft"]["peak_first"] and not O.under_resolved(d["ft"]["peak_first"]):
            d["ftd"]["source"] = "cadence_check"
            pa, pb = d["ft"]["peak_first"], d["ftd"]["peak_first"]
            checks.append(dict(dataset=key[0], arm=key[1], nh=key[2], seed=key[3], cadence5=dict(chi_peak=pa["chi_peak"], chih_peak=pa.get("chih_peak"), chiabs_peak=pa["chiabs_peak"], step_at_peak=pa["step_at_peak"], w_at_peak=pa["w_at_peak"], n_points_in_rise=pa["n_points_in_rise"]),
                               dense=dict(chi_peak=pb["chi_peak"], chih_peak=pb.get("chih_peak"), chiabs_peak=pb["chiabs_peak"], step_at_peak=pb["step_at_peak"], w_at_peak=pb["w_at_peak"], n_points_in_rise=pb["n_points_in_rise"]) if pb else None,
                               dense_over_cadence5=(pb["chi_peak"] / pa["chi_peak"]) if pb else None, dense_over_cadence5_hidden=(pb.get("chih_peak", 0) / pa.get("chih_peak", 1)) if pb else None,
                               rule="amendment 3: a dense peak more than 10 percent above the cadence-5 reading sends every seed of the shape to the dense cadence"))
    return mine, checks


def cmd_analyze(a):
    mine, checks = assign_sources(O.my_realizations())
    decl = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    table = {}
    for r in mine:
        lr = layer_reading(r)
        if not lr:
            continue
        if r["source"] == "cadence_check":
            continue
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}"
        e = table.setdefault(key, dict(dataset=r["dataset"], arm=r["arm"], nh=r["nh"], n_v=r["n_v"], N=r["N"], harmonic_mean=harmonic_mean(r["n_v"], r["nh"]), realizations=[]))
        e["realizations"].append(dict(id=r["id"], seed=r["seed"], source=r["source"], departures=r["departures"], order=r["order"], window=r["window"], **lr))
    Q = ("chi_v", "chi_h", "chiabs_v", "chiabs_h")
    for e in table.values():
        rs = [x for x in e["realizations"] if not x["under_resolved"]]
        e["n_under_resolved"] = len(e["realizations"]) - len(rs); e["n_resolved"] = len(rs)
        for q in Q:
            e[q] = O.gstats([x.get(q) for x in rs])
            e[f"{q}_over_sqrt_layer"] = (e[q]["gmean"] / math.sqrt(e["n_v"] if q.endswith("_v") else e["nh"])) if e[q] else None
        for q in ("w_v", "w_h", "w_abs_v", "w_abs_h", "step_v", "step_h", "chih_over_chi_at_peak", "mh_over_mv_at_peak", "chiabsh_over_chiabs_at_peak", "slaving_lhs", "slaving_rhs", "tau_v", "tau_h", "n_points_in_rise", "align_v"):
            vals = [x[q] for x in rs if x.get(q) is not None]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["first_modes"] = sorted({x["first_mode"] for x in e["realizations"]})
        if e["chi_v"] and e["chi_h"]:
            e["geometric_mean_full"] = math.sqrt(e["chi_v"]["gmean"] * e["chi_h"]["gmean"])
        if e["chiabs_v"] and e["chiabs_h"]:
            e["geometric_mean_connected"] = math.sqrt(e["chiabs_v"]["gmean"] * e["chiabs_h"]["gmean"])
    # the swap ratios (N_h 3136 over N_h 196) per machine against the declared bands
    ratios = {}
    for arm in ARMS:
        ea = table.get(f"{DATASET}_{arm}_nh196"); eb = table.get(f"{DATASET}_{arm}_nh3136")
        if not (ea and eb):
            continue
        rr = {q: ratio_of(ea[q], eb[q], q) for q in Q}
        gm = {}
        for form, qa, qb in (("full", "chi_v", "chi_h"), ("connected", "chiabs_v", "chiabs_h")):
            if ea[qa] and ea[qb] and eb[qa] and eb[qb]:
                la = 0.5 * (math.log(ea[qa]["gmean"]) + math.log(ea[qb]["gmean"])); lb = 0.5 * (math.log(eb[qa]["gmean"]) + math.log(eb[qb]["gmean"]))
                gm[form] = dict(a=math.exp(la), b=math.exp(lb), ratio=math.exp(lb - la))
        pred = (decl.get("predictions", {}).get("circuit" if arm == "paper" else "rbm", {}))
        verdicts = {}
        if arm == "paper":
            bands = dict(chiabs_v=pred.get("connected_visible", {}).get("band"), chiabs_h=pred.get("connected_hidden", {}).get("band"), chi_v=pred.get("full_visible", {}).get("band_own_size"), chi_h=pred.get("full_hidden", {}).get("band"))
        else:
            bands = dict(chiabs_v=pred.get("connected", {}).get("band"), chiabs_h=pred.get("connected", {}).get("band"), chi_v=pred.get("full_visible", {}).get("band"), chi_h=pred.get("full_hidden", {}).get("band"))
        for q in Q:
            if rr[q] and bands.get(q):
                lo, hi = bands[q]; verdicts[q] = dict(band=bands[q], inside=bool(lo <= rr[q]["ratio"] <= hi), sigmas_from_own_size=(rr[q]["log_ratio"] - math.log(4.0 if q.endswith("_h") else 1.0)) / rr[q]["log_se"] if rr[q]["log_se"] else None,
                                                     sigmas_from_n_based=(rr[q]["log_ratio"] - math.log(2.0)) / rr[q]["log_se"] if rr[q]["log_se"] else None)
        ratios[arm] = dict(ratios=rr, geometric_mean=gm, verdicts=verdicts, own_size_prediction=dict(chi_v=1.0, chi_h=4.0, chiabs_v=1.0, chiabs_h=4.0), n_based_prediction=dict(chi_v=2.0, chi_h=2.0, chiabs_v=2.0, chiabs_h=2.0))
    # the layer split against the declared rules
    split = {}
    for key, e in table.items():
        x = e["nh"] / e["n_v"]
        split[key] = dict(chih_over_chi=e["chih_over_chi_at_peak_mean"], sqrt_ratio=math.sqrt(x), mh_over_mv=e["mh_over_mv_at_peak_mean"], quarter_power=x ** -0.25,
                          slaving_lhs=e["slaving_lhs_mean"], slaving_rhs=e["slaving_rhs_mean"], slaving_ratio=(e["slaving_lhs_mean"] / e["slaving_rhs_mean"]) if e.get("slaving_rhs_mean") else None,
                          chi_h_from_slaving_with_sqrt_rule=(e["chi_v"]["gmean"] * math.sqrt(x)) if e["chi_v"] else None)
    res = dict(table=table, ratios=ratios, split=split, cadence_checks=checks, part_q_planted_pair=part_q_pair(), constants=decl.get("constants_read_before_the_rows", {}).get("rows"), realizations=[{k: v for k, v in r.items() if k != "_curve"} for r in mine],
               note="first-transition peaks along u1 (visible, N_v chi, paramagnet 1) and v1 (hidden, N_h chi^h); Part Q's estimator; ratios are N_h 3136 over N_h 196 at N_v 784", written=utcnow())
    jdump(res, ROOT / "analysis.json")
    # tables.md
    def f(x, fmt="{:.3g}"):
        return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"
    L = [f"# The swap test on binarized MNIST 28x28 (analysis.json; written {res['written']})", "",
         "## Per shape and machine (geometric mean over resolved realizations; log sd in parentheses)", "",
         "| machine | N_v | N_h | N_h / N_v | n | visible peak N_v chi (realizations) | / sqrt(N_v) | hidden peak N_h chi^h | / sqrt(N_h) | connected visible | / sqrt(N_v) | connected hidden | / sqrt(N_h) | chi^h / chi at the peak | m_h / m_v | w_eff at peak (v / h) | tau | points in rise | first mode | step at peak |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(table.items(), key=lambda kv: (kv[1]["arm"], kv[1]["nh"])):
        if not e["chi_v"]:
            ur = ", ".join(f"{x['chi_v']:.1f} (seed {x['seed']})" for x in e["realizations"] if x["under_resolved"])
            L.append(f"| {e['arm']} | {e['n_v']} | {e['nh']} | {e['nh'] / e['n_v']:.2f} | 0 | no resolved realization yet; under-resolved (excluded): {ur} | - | - | - | - | - | - | - | - | - | - | - | - | {e['first_modes']} | - |")
            continue
        vals = ", ".join(f"{v:.1f}" for v in e["chi_v"]["values"])
        if e["n_under_resolved"]:
            vals += "; under-resolved, excluded: " + ", ".join(f"{x['chi_v']:.1f} (seed {x['seed']})" for x in e["realizations"] if x["under_resolved"])
        L.append(f"| {e['arm']} | {e['n_v']} | {e['nh']} | {e['nh'] / e['n_v']:.2f} | {e['n_resolved']} | {e['chi_v']['gmean']:.1f} ({f(e['chi_v']['log_sd'], '{:.3f}')}) [{vals}] | {f(e['chi_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f(e['chi_h'] and e['chi_h']['gmean'], '{:.1f}')} ({f(e['chi_h'] and e['chi_h']['log_sd'], '{:.3f}')}) | {f(e['chi_h_over_sqrt_layer'], '{:.3f}')} | {f(e['chiabs_v'] and e['chiabs_v']['gmean'], '{:.2f}')} | {f(e['chiabs_v_over_sqrt_layer'], '{:.3f}')} | "
                 f"{f(e['chiabs_h'] and e['chiabs_h']['gmean'], '{:.2f}')} | {f(e['chiabs_h_over_sqrt_layer'], '{:.3f}')} | {f(e['chih_over_chi_at_peak_mean'], '{:.3f}')} | {f(e['mh_over_mv_at_peak_mean'], '{:.3f}')} | {f(e['w_v_mean'], '{:.3f}')} / {f(e['w_h_mean'], '{:.3f}')} | {f(e['tau_v_mean'], '{:.1f}')} | {f(e['n_points_in_rise_mean'], '{:.0f}')} | {e['first_modes']} | {f(e['step_v_mean'], '{:.0f}')} |")
    L += ["", "## The swap ratios, N_h 3136 over N_h 196 at N_v 784 (analysis.json ratios)", "",
          "| machine | quantity | peak at N_h 196 | peak at N_h 3136 | ratio | 16 to 84 | own-size prediction | N-based prediction | declared band | inside | sigmas from own size | sigmas from N-based |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, rr in ratios.items():
        for q in Q:
            r = rr["ratios"][q]; v = rr["verdicts"].get(q, {})
            if r:
                L.append(f"| {arm} | {q} | {r['a']:.2f} | {r['b']:.2f} | {r['ratio']:.2f} | {r['ratio_16_84'][0]:.2f} to {r['ratio_16_84'][1]:.2f} | {rr['own_size_prediction'][q]:.1f} | {rr['n_based_prediction'][q]:.1f} | {v.get('band')} | {v.get('inside')} | {f(v.get('sigmas_from_own_size'), '{:.1f}')} | {f(v.get('sigmas_from_n_based'), '{:.1f}')} |")
        for form, g in rr["geometric_mean"].items():
            L.append(f"| {arm} | geometric mean of the layers ({form}) | {g['a']:.2f} | {g['b']:.2f} | {g['ratio']:.2f} | - | 2.0 | 2.0 | - | - | - | - |")
    L += ["", "## The layer split at the visible peak (analysis.json split)", "", "| machine | N_h | chi^h / chi | sqrt(N_h / N_v) | m_h / m_v | (N_v / N_h)^(1/4) | slaving lhs chi^h / chi | slaving rhs (N_h / N_v) (m_h / m_v)^2 | lhs / rhs |", "|---|---|---|---|---|---|---|---|---|"]
    for key, s in sorted(split.items(), key=lambda kv: (table[kv[0]]["arm"], table[kv[0]]["nh"])):
        e = table[key]
        L.append(f"| {e['arm']} | {e['nh']} | {f(s['chih_over_chi'], '{:.3f}')} | {s['sqrt_ratio']:.3f} | {f(s['mh_over_mv'], '{:.3f}')} | {s['quarter_power']:.3f} | {f(s['slaving_lhs'], '{:.3f}')} | {f(s['slaving_rhs'], '{:.3f}')} | {f(s['slaving_ratio'], '{:.3f}')} |")
    if checks:
        L += ["", "## Cadence checks (analysis.json cadence_checks): a seed's cadence-5 row against its dense re-run (chi at every update through the top)", "", "| machine | N_h | seed | cadence 5: visible / hidden / connected (points in rise) | dense: visible / hidden / connected (points in rise) | dense over cadence 5 (visible, hidden) |", "|---|---|---|---|---|---|"]
        for c in checks:
            a5, dn = c["cadence5"], c["dense"]
            L.append(f"| {c['arm']} | {c['nh']} | {c['seed']} | {a5['chi_peak']:.1f} / {f(a5['chih_peak'], '{:.1f}')} / {a5['chiabs_peak']:.2f} ({a5['n_points_in_rise']}) | {dn['chi_peak']:.1f} / {f(dn['chih_peak'], '{:.1f}')} / {dn['chiabs_peak']:.2f} ({dn['n_points_in_rise']}) | {c['dense_over_cadence5']:.3f}, {f(c['dense_over_cadence5_hidden'], '{:.3f}')} |" if dn else f"| {c['arm']} | {c['nh']} | {c['seed']} | {a5['chi_peak']:.1f} | - | - |")
    pq = res["part_q_planted_pair"]
    if pq:
        L += ["", "## Part Q's planted pair beside (results/e4_rkm_offdiag/first_transition.json)", "", "| machine | (N_v, N_h) | visible peak | hidden peak | connected visible | chi^h / chi | w_eff | tau | n |", "|---|---|---|---|---|---|---|---|---|"]
        for k, e in pq.items():
            L.append(f"| {e['arm']} | ({e['n_v']}, {e['nh']}) | {e['chi_v']:.1f} | {f(e['chi_h'], '{:.1f}')} | {f(e['chiabs_v'], '{:.2f}')} | {f(e['chih_over_chi'], '{:.3f}')} | {f(e['w_at_peak'], '{:.3f}')} | {f(e['tau'], '{:.1f}')} | {e['n']} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); table = res["table"]; pq = res.get("part_q_planted_pair", {})
    mine, _ = assign_sources(O.my_realizations())
    arm_name = {"paper": "binarized Kirchhoff machine (circuit)", "rbm_pcd": "ordinary RBM (matched init)"}
    # 1. the swap test: each layer's peak against its own size; real data (this task) beside Part Q's planted pair
    for form, qv, qh, ylabel, cs in (("full", "chi_v", "chi_h", "first-transition peak (full chi, paramagnet 1)", 0.93), ("connected", "chiabs_v", "chiabs_h", "first-transition peak (connected within-well chi)", 0.275)):
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        for j, arm in enumerate(ARMS):
            x = ax[j]
            for key, e in table.items():
                if e["arm"] != arm or not e.get(qv):
                    continue
                for r in e["realizations"]:
                    if r["under_resolved"]:
                        continue
                    x.plot(e["n_v"], r[qv], "o", color="C0", ms=5, alpha=0.5); x.plot(e["nh"], r[qh], "s", color="C3", ms=5, alpha=0.5)
                x.plot(e["n_v"], e[qv]["gmean"], "o", color="C0", ms=10, mfc="none", mew=2, label=f"MNIST 28x28 (784, {e['nh']}): visible layer" if e["nh"] == 196 else None)
                x.plot(e["nh"], e[qh]["gmean"], "s", color="C3", ms=10, mfc="none", mew=2, label=f"MNIST 28x28 (784, {e['nh']}): hidden layer" if e["nh"] == 196 else None)
                x.annotate(f"({e['n_v']}, {e['nh']})", (e["nh"], e[qh]["gmean"]), textcoords="offset points", xytext=(6, -12), fontsize=7, color="C3")
            for k, e in pq.items():
                if e["arm"] != arm:
                    continue
                yv = e["chi_v"] if form == "full" else e["chiabs_v"]; yh = e["chi_h"] if form == "full" else None
                x.plot(e["n_v"], yv, "o", color="gray", ms=8, mfc="none", label="planted pair, Part Q: visible layer" if e["n_v"] == 500 else None)
                if yh:
                    x.plot(e["nh"], yh, "s", color="gray", ms=8, mfc="none", label="planted pair, Part Q: hidden layer" if e["n_v"] == 500 else None)
                    x.annotate(f"({e['n_v']}, {e['nh']})", (e["nh"], yh), textcoords="offset points", xytext=(6, -12), fontsize=7, color="gray")
            Ns = np.array([100.0, 5000.0])
            x.plot(Ns, cs * np.sqrt(Ns), ":", color="k", lw=1, label=f"own size: {cs} sqrt(N_layer)")
            if arm == "rbm_pcd":
                for nh, mk in ((196, "^"), (3136, "v")):
                    hm = harmonic_mean(N_V, nh); x.axvline(hm, color="C2", ls="--", lw=0.8)
                    x.annotate(f"harmonic mean (784, {nh}) = {hm:.0f}", (hm, 2.0 if form == "full" else 1.2), rotation=90, fontsize=7, color="C2", va="bottom")
            x.set_xscale("log"); x.set_yscale("log"); x.set_xlabel("size of the layer the peak is read on (N_v for the visible, N_h for the hidden)"); x.set_ylabel(ylabel)
            x.set_title(f"{arm_name[arm]}: {form} peaks, real data (color) beside planted (gray)", fontsize=9); x.legend(fontsize=7); x.grid(alpha=0.3, which="both")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / f"swap_test_{form}.png", dpi=130); plt.close(fig)
    # 2. the rises against w_eff per shape and machine, both layers, every realization
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for i, arm in enumerate(ARMS):
        for j, nh in enumerate((196, 3136)):
            x = ax[i, j]
            for r in mine:
                if r["arm"] != arm or r["nh"] != nh or not r["peak_first"]:
                    continue
                c = r["_curve"]; fin = np.isfinite(c["chi_first"])
                x.plot(c["w"], c["chi"], "-", color="gray", lw=0.5, alpha=0.4)
                ln, = x.plot(c["w"][fin], c["chi"][fin], "o-", ms=2.5, lw=0.9, label=f"seed {r['seed']} ({r['source']}): visible peak {r['peak_first']['chi_peak']:.1f}")
                if "chih" in c:
                    x.plot(c["w"][fin], c["chih"][fin], "x--", ms=3, lw=0.7, color=ln.get_color(), alpha=0.7, label=f"seed {r['seed']}: hidden peak {r['peak_first'].get('chih_peak', float('nan')):.1f}")
            x.axvline(1.0, color="k", ls=":", lw=0.8); x.set_yscale("log"); x.set_xlim(0.6, 1.6)
            x.set_xlabel("effective coupling w_eff of the top mode"); x.set_ylabel("N_v chi (visible, circles) and N_h chi^h (hidden, crosses)")
            x.set_title(f"{'circuit' if arm == 'paper' else 'ordinary RBM'}, (N_v 784, N_h {nh}): the first transition's window (gray: the whole row)", fontsize=8); x.legend(fontsize=6)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "rises.png", dpi=130); plt.close(fig)
    # 3. the ratios against the predictions
    fig, ax = plt.subplots(1, 1, figsize=(8, 4.5))
    labels = []; k = 0
    for arm in ARMS:
        rr = res["ratios"].get(arm)
        if not rr:
            continue
        for q in ("chi_v", "chi_h", "chiabs_v", "chiabs_h"):
            r = rr["ratios"][q]
            if not r:
                continue
            ax.errorbar(k, r["ratio"], yerr=[[r["ratio"] - r["ratio_16_84"][0]], [r["ratio_16_84"][1] - r["ratio"]]], fmt="o", color="C0" if arm == "paper" else "C2", capsize=3)
            ax.plot(k, rr["own_size_prediction"][q], "_", color="k", ms=18, mew=2, label="own-size law" if k == 0 else None)
            ax.plot(k, rr["n_based_prediction"][q], "_", color="C1", ms=18, mew=2, label="N-based laws (sqrt(N_v N_h) or the harmonic mean)" if k == 0 else None)
            labels.append(f"{'circuit' if arm == 'paper' else 'RBM'}\n{q}"); k += 1
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=8); ax.set_yscale("log"); ax.set_ylabel("peak ratio, (784, 3136) over (784, 196)")
    ax.set_yticks([0.5, 1, 2, 4, 8]); ax.set_yticklabels(["0.5", "1", "2", "4", "8"]); ax.grid(alpha=0.3, axis="y"); ax.legend(fontsize=8)
    ax.set_title("the swap ratios on binarized MNIST 28x28 against the two families of laws (points: measured, 16 to 84 band)", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "ratios.png", dpi=130); plt.close(fig)
    print("figures written")


def live_rows():
    """The number of this task's row processes alive (pilot or run), counted from the process table (every lane's refresher writes the one
    coordination file, so the count is read live rather than passed)."""
    import subprocess
    try:
        out = subprocess.run(["pgrep", "-fc", "[e]4_fss_mnist28.py (pilot|run) "], capture_output=True, text=True).stdout.strip()
        return int(out or 0)
    except Exception:
        return 0


def cmd_coord(a):
    d = dict(agent="clln_edges_fss_mnist28_agent",
             task="clln-edges E4 (task clln-e4-fss-mnist28): the swap test of the per-layer finite-size laws on binarized MNIST 28x28 at N_h 196 and 3136; CPU only, single-thread torch, one lane on logical core 14 (a second on 7 or 8 only when coordinator frees it), no GPU process",
             proc_pattern="e4_fss_mnist28.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else max(int(a.cpu), live_rows()), gpu_procs=0, gpu_note="none: CPU only by the brief", lanes="logical cores 14, 7, 8 (coordinator 2026-10-29T01:40Z)"),
             granted_to_peer=dict(cpu_cores=31, gpu_procs=8, note="logical core 14 only (plus 7 or 8 on coordinator's word); nothing on 9-11, 25-27, 17, 18, 0, 2-6, 15, 16, 22-24, 28, 29, 12, 13"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the real-data swap test the finite-size note ranks second for PRL level; rows costed in results/e4_fss_mnist28/bench.json")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("data", "declare", "schedule", "figures", "queue", "analyze"):
        sub.add_parser(name)
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+", default=list(SHAPES)); s.add_argument("--arms", nargs="+", default=list(ARMS)); s.add_argument("--n-upd", type=int, default=5)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True, choices=list(ARMS)); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default="", help="chi schedule as until:every,..."); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0)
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
