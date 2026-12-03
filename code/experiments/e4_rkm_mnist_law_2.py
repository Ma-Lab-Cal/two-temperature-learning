"""Task clln-e4-rkm-mnist-law-2: the per-node heat law, centered MNIST at the 0.1x rate, and the thread's own data at the 0.1x rate (the two
follow-ups the MNIST heat-law scout ranked first; docs/E4_PHASE.md Part AF 2026-10-28: "the entropy production thread and
dissipation per flip thread ... keep progressing on it").

What is reused: the heat-law driver experiments/e4_rkm_mnist_law.py as landed (its Run, its recording chain at every chi checkpoint with the
per-pair ordered energies, the exact frozen fractions, the per-node slope means and the uniform-gain companion chain, its analysis: law fits,
onsets, the amended detector), installed under this task's root. Added here and nowhere else:

  Part 1 (theory, then the landed rows, no new training): results/e4_rkm_mnist_law_2/derivation.md (the per-node first-order law and the per-node
    onset) and the reader `part1`: the landed rows store layer MEANS only (slope_v_mean, rhov_pk, q_v), so the reader REPLAYS a landed row's
    deterministic training stream (the same seed, minibatch stream and checkpoint draws; the chi chains skipped except at the target
    checkpoints, where the landed chain is rerun bit for bit as the identity check) to the init, the second pair's departure and the end, and
    runs there a NODE-LEVEL chain (`node_chain`: the same random stream as rkm_noneq.run_chain with per-node, per-chain accumulators of the field,
    the conditional mean, their covariance, the slope and the time means) from which the per-node fluctuation heats, the per-node slopes and
    frozen fractions, the exact linearized two-sweep gain along every pair and the derivation's per-node forms are evaluated against the
    landed numbers. The fitted-k predictions of the forms along a row come from the landed series (series.json) and need no chain.

  Part 2 (centered data at the 0.1x rate): datasets mnist7c and mnist14c, "the per-pixel mean removed before binarization": the grey pixel
    values of the class-balanced 6000-image subset (the collapse scout's draw) minus that subset's per-pixel mean, +1 where positive else -1.
    A DECLARED DATA PREPROCESSING OF THIS SCOUT ONLY, labelled so in every file and never carried to any headline. Note (data/data_report.json):
    it does not zero the binarized mean, a pixel whose grey mean is near zero stays dark; the squared mean per pixel falls from 0.70 to 0.45
    (7x7) and from 0.67 to 0.56 (14x14).
  Part 3 (the landed binarization at the 0.1x rate, tag r0p1).
  The rows: NodeRun = the heat-law Run with (i) the per-node frozen fractions q_i and slope factors s_i of both layers at every chi checkpoint
    (node.npz, untracked), (ii) W, a, b snapshots at the init, at every tracked pair's departure (the first chi checkpoint with |e_k| > 0.02)
    and at the end (snaps.npz, untracked), (iii) the uniform-gain companion chain at every k-th chi checkpoint (COMPANION_EVERY per shape:
    its cost equals the recording chain's).

Commands (results under results/e4_rkm_mnist_law_2/): data, bench, declare, amend, run, rows, part1, analyze, figures, coord, status.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.special import erfinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_dissip_theory as T  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_mnist_law_2"
ROOT = results_dir(EXP)
LANDED = results_dir("e4_rkm_mnist_law")
COORD = Path("coord/clln_edges_rkm_mnist_law_2_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
N_PAIRS = ML.N_PAIRS
E_ON = ML.E_ON
SQRT2PI = math.sqrt(2.0 / math.pi)

# the centered sets: the collapse scout's MNIST path with the subset's per-pixel grey mean subtracted before the threshold at zero
CENTERED = {"mnist7c": dict(kind="mnist", pool=4, n_v=49, centered=True), "mnist14c": dict(kind="mnist", pool=2, n_v=196, centered=True)}
SHAPES = {"m7c_h196": ("mnist7c", 196), "m14c_h196": ("mnist14c", 196), "m14c_h784": ("mnist14c", 784), "m14c_h49": ("mnist14c", 49),
          "m7_h196": ("mnist7", 196), "m14_h196": ("mnist14", 196), "m14_h784": ("mnist14", 784)}
ARMS = ("paper", "rbm_1t")
RATE_FACTOR = 0.1                       # the brief: the collapse scout's protocol at 0.1x its rate
STEPS2 = 150000                         # the declared budget (stage 1: the stage-0 rule read on the m7c_h196 pilot; the pilots ran to the 300000 cap)
CHI_SCHEDULE2 = [(1000, 20), (10000, 100), (50000, 500), (150000, 1250)]      # 300 chi checkpoints over the budget (the pilots' schedule continued with (300000, 2500))
COMPANION_EVERY = {784: 4}              # the uniform-gain companion chain at every k-th chi checkpoint on the N_h 784 shapes (1 elsewhere)
_ORIG = {}


def install():
    """The heat-law driver's machinery (and the scouts' under it) moved to this task's root, the centered sets and this task's shapes registered."""
    if _ORIG:
        return
    ML.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, ML_ROOT=ML.ROOT, ML_COORD=ML.COORD,
                 DATASETS=dict(C.DATASETS), ML_SHAPES=dict(ML.SHAPES), build_dataset=C.build_dataset)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; ML.ROOT = ROOT; ML.COORD = COORD
    C.DATASETS.update(CENTERED); ML.SHAPES.update(SHAPES)
    C.build_dataset = build_dataset


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    ML.ROOT = _ORIG["ML_ROOT"]; ML.COORD = _ORIG["ML_COORD"]; C.build_dataset = _ORIG["build_dataset"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    for k in list(ML.SHAPES):
        if k not in _ORIG["ML_SHAPES"]:
            del ML.SHAPES[k]
    _ORIG.clear()
    ML.restore()


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def build_dataset(name):
    """The collapse scout's builder, plus the centered sets (DECLARED PREPROCESSING OF THIS SCOUT ONLY): the same class-balanced draw of 6000
    training-pool images (600 per class, numpy default_rng(4242)), the subset's per-pixel grey mean subtracted, +1 where the centered value is
    positive, else -1; the grey mean per pixel is stored beside the spins."""
    spec = C.DATASETS[name]
    if not spec.get("centered"):
        return _ORIG["build_dataset"](name)
    from clln_edges import data as cd
    d = cd.load_images("mnist", pool=spec["pool"])
    x, y = d[0], d[1]; pool_idx = d.train_pool
    rng = np.random.default_rng(C.DATA_SEED)
    idx = np.sort(np.concatenate([rng.choice(pool_idx[y[pool_idx] == c], C.PER_CLASS, replace=False) for c in range(10)]))
    X = x[idx].astype(np.float64); mu = X.mean(0)
    s = np.where(X - mu[None] > 0.0, 1.0, -1.0).astype(np.float64)
    return dict(spins=s, indices=idx, labels=y[idx], grey_mean=mu, preprocessing=np.array("centered: per-pixel grey mean of the 6000-image subset removed before the threshold at 0 (task clln-e4-rkm-mnist-law-2 only)"))


def cmd_data(a):
    import hashlib
    rep = {}; old = jload(LANDED / "data" / "data_report.json")
    for name in ("mnist7", "mnist14", "mnist7c", "mnist14c"):
        D = C.get_data(name); S = D["spins"]; p = C.data_path(name)
        m = S.mean(0); ce = D["cov_eig"]; mean_dir = D["mean"] / np.linalg.norm(D["mean"])
        row = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(m).mean()), mean_sq_per_pixel=float((m ** 2).mean()),
                   n_pixels_abs_mean_above_0p9=int((np.abs(m) > 0.9).sum()), n_pixels_abs_mean_below_0p3=int((np.abs(m) < 0.3).sum()), n_constant_pixels=int((np.abs(m) > 0.999).sum()),
                   cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)), gap_over_bulk=[float((ce[i] - ce[i + 1]) / ce[base.K_MODES]) for i in range(base.K_MODES)],
                   chi_data_mean_mode=float(mean_dir @ np.cov(S.T) @ mean_dir), sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), path=str(p),
                   centered=bool(C.DATASETS[name].get("centered", False)),
                   preprocessing=("centered: the subset's per-pixel grey mean removed before the threshold at 0 (a declared preprocessing of task clln-e4-rkm-mnist-law-2 only, never a headline input)"
                                  if C.DATASETS[name].get("centered") else "the collapse scout's binarization (pixels / 255 area-pooled, threshold 0.5)"))
        if name in old:
            row["same_as_landed"] = bool(abs(row["frac_on"] - old[name]["frac_on"]) < 1e-12 and np.allclose(ce[:8], old[name]["cov_eig_top8"]))
        rep[name] = row; print(name, json.dumps({k: v for k, v in row.items() if k not in ("cov_eig_top8",)}))
    jdump(rep, ROOT / "data" / "data_report.json")


def rates():
    """0.1x the collapse scout's sized rate on every set and arm (W in the circuit's units on both arms, the heat-law scout's convention)."""
    cr = jload(results_dir("e4_rkm_collapse") / "rates.json")
    r = RATE_FACTOR * cr["mnist7"]["paper"]
    return {ds: {arm: r for arm in ARMS} for ds in set(v[0] for v in SHAPES.values()) | {"mnist7", "mnist14"}}


def shape_of(name):
    return SHAPES[name]


def run_setting(dataset, nh, steps=STEPS2, chi_schedule=None):
    S = ML.run_setting(dataset, nh, steps=steps, chi_schedule=chi_schedule or CHI_SCHEDULE2)
    S["sizes"] = {ds: sorted({n for d, n in SHAPES.items() if d == ds} | {n for d, n in SHAPES.values() if d == ds}) for ds in C.DATASETS if C.DATASETS[ds]["kind"] == "mnist"}
    S["rbm_sigma0"] = B.rbm_sigma0(C.DATASETS[dataset]["n_v"], nh, dataset, S)
    return S


# ---------------------------------------------------------------------------------------------------------------------
# the node-level chain (Part 1's instrument; the same random stream as rkm_noneq.run_chain)
# ---------------------------------------------------------------------------------------------------------------------
def node_chain(chain, v0, n_sweeps, gen, burn):
    """Block Gibbs (hidden then visible) with rkm_noneq.run_chain's random stream (one (B, N_h) then one (B, N_v) uniform draw per sweep), accumulating
    PER NODE AND PER CHAIN over the sweeps t >= burn: the pre-gain field F (with the bias), the conditional mean m = erf(a / sqrt 2) of the NEW state, their
    product (for the per-chain covariance = the node's fluctuation heat), the slope exp(-a^2 / 2) (the exact Stein slope of the response, sqrt(2 / pi) times
    its mean), the link argument a and a^2, the new state and its square (the per-chain time means: the per-node frozen fraction q and the slope factor
    exp(-(erfinv m_time)^2)), and the per-node parts of the linearized entropy production 0.5 L1 (s' - s) a. Returns a dict of numpy arrays (B, N)
    plus the layer totals that rkm_noneq.entropy_summary would report (sigma_lin raw and the flips), so a run from the same v0 and seed reproduces the
    recorded chain's layer sums to roundoff (the identity check)."""
    v = v0.double(); Bn = v.shape[0]
    W = chain.W; gh = chain.gain_h(); gv = chain.gain_v(); L1 = chain.L1
    bh = chain.b + chain.field_h; av_ = chain.a + chain.field_v; sh_ = chain.shift_h; sv_ = chain.shift_v
    h = chain.sample_h(v, gen)
    n_v, n_h = W.shape
    acc = {k: torch.zeros(Bn, n, dtype=torch.float64) for k, n in (("Fh", n_h), ("mh", n_h), ("Fmh", n_h), ("slh", n_h), ("ah", n_h), ("ah2", n_h), ("h", n_h), ("linh", n_h), ("fliph", n_h),
                                                                     ("Fv", n_v), ("mv", n_v), ("Fmv", n_v), ("slv", n_v), ("av", n_v), ("av2", n_v), ("v", n_v), ("linv", n_v), ("flipv", n_v))}
    n_acc = 0; sig = torch.zeros(Bn, dtype=torch.float64); lin = torch.zeros(Bn, dtype=torch.float64); dEh = torch.zeros(Bn, dtype=torch.float64)
    for t in range(n_sweeps):
        Fh = v @ W
        Ft = Fh + bh[None]
        ah = Ft * gh[None] + sh_[None]
        p, L = chain.p_and_L(ah)
        u = torch.rand(ah.shape, generator=gen, dtype=torch.float64)
        h_new = torch.where(u < p, 1.0, -1.0).double()
        dh = h_new - h
        Fv = h_new @ W.T
        Fvt = Fv + av_[None]
        av = Fvt * gv[None] + sv_[None]
        pv, Lv = chain.p_and_L(av)
        u = torch.rand(av.shape, generator=gen, dtype=torch.float64)
        v_new = torch.where(u < pv, 1.0, -1.0).double()
        dv = v_new - v
        if t >= burn:
            mh = 2.0 * p - 1.0; mv = 2.0 * pv - 1.0
            acc["Fh"] += Ft; acc["mh"] += mh; acc["Fmh"] += Ft * mh; acc["slh"] += torch.exp(-0.5 * ah * ah); acc["ah"] += ah; acc["ah2"] += ah * ah; acc["h"] += h_new
            acc["linh"] += 0.5 * L1 * dh * ah; acc["fliph"] += (dh != 0).double()
            acc["Fv"] += Fvt; acc["mv"] += mv; acc["Fmv"] += Fvt * mv; acc["slv"] += torch.exp(-0.5 * av * av); acc["av"] += av; acc["av2"] += av * av; acc["v"] += v_new
            acc["linv"] += 0.5 * L1 * dv * av; acc["flipv"] += (dv != 0).double()
            sig += 0.5 * (dh * L).sum(1) + 0.5 * (dv * Lv).sum(1); lin += 0.5 * L1 * (dh * ah).sum(1) + 0.5 * L1 * (dv * av).sum(1); dEh += -(Fh * dh).sum(1) - dh @ bh
            n_acc += 1
        h, v = h_new, v_new
    out = {k: (x / n_acc).numpy() for k, x in acc.items()}
    out["n_sweeps_acc"] = n_acc; out["B"] = Bn
    out["sigma_lin_raw"] = float((lin / n_acc).mean()); out["sigma_raw"] = float((sig / n_acc).mean()); out["dE_h"] = float((dEh / n_acc).mean())
    out["flips_per_sweep"] = float(out["fliph"].sum(1).mean() + out["flipv"].sum(1).mean())
    out["gain_h"] = gh.numpy(); out["gain_v"] = gv.numpy(); out["L1"] = L1
    return out


def basis_free_count(vc, hc, n_v, n_h, e_on=E_ON):
    """The basis-free count of frozen directions (amendment 2): from the chains' time means vc (B, N_v) and hc (B, N_h), the singular values of the
    cross-covariance <vc hc^T>_c / sqrt(N_v N_h) and the eigenvalues of <vc vc^T>_c / N_v (both descending) and the number of each above e_on. The singular
    values' sum bounds e_tot from above, with equality when W's singular pairs carry the ordered state; unlike the per-pair energies e_k, which measure a
    frozen state's projection on W's CURRENT basis (a rotating or near-degenerate pair reads a "second feature" where one direction froze), the count
    does not depend on W's basis. Returns (sv_c, ev_c, n_modes_cvh, n_modes_cvv)."""
    vc = np.asarray(vc); hc = np.asarray(hc)
    sv_c = np.linalg.svd(vc.T @ hc / (vc.shape[0] * math.sqrt(n_v * n_h)), compute_uv=False)
    ev_c = np.sort(np.linalg.eigvalsh(vc.T @ vc / (vc.shape[0] * n_v)))[::-1]
    return sv_c, ev_c, int((sv_c > e_on).sum()), int((ev_c > e_on).sum())


def secant_at(e, y, e_min=0.2):
    """The secant reader of Part 1 (b): at the FIRST checkpoint whose ordered energy e reaches e_min, the secant from the init (1 - y) / e, with y the heat
    over its init; (None, None) when the row never reaches e_min. On a row that saturates early the whole-row least-squares k is the secant to the saturated
    cluster, not this onset secant (derivation.md statement 4)."""
    e = np.asarray(e, dtype=float); y = np.asarray(y, dtype=float)
    i2 = int(np.argmax(e >= e_min)) if (e >= e_min).any() else None
    return i2, (float((1 - y[i2]) / e[i2]) if i2 is not None else None)


def node_summary(res, chain, U=None, V=None):
    """From a node-level chain: the per-node fluctuation heats Phi_j = <cov_c(F_j, m_j)>_c (the A phase for the hidden layer, the B phase for the visible),
    the layer sums and the uniform-gain heat Q = Phi_v - Phi_h, the gain-weighted linearized parts (the recorded sigma_lin's per-node pieces), the per-node
    frozen fractions q = <m_time^2>_c, the slope factors from the time means and the exact slopes <exp(-a^2 / 2)>, the per-node measured link-argument
    mean and variance, and the derivation's per-node predictions: the node's paramagnetic heat P (from V0 = g^2 sum W^2), its predicted field variance
    V_pred = g^2 sum_W^2 (1 - q_source) and the Gaussian-field forms with the measured and the predicted variances."""
    W = chain.W.numpy(); gh = res["gain_h"]; gv = res["gain_v"]; n_v, n_h = W.shape
    covh = (res["Fmh"] - res["Fh"] * res["mh"]).mean(0); covv = (res["Fmv"] - res["Fv"] * res["mv"]).mean(0)      # per node, per-chain covariance averaged
    q_h = (res["h"] ** 2).mean(0); q_v = (res["v"] ** 2).mean(0)
    s_h = np.exp(-(erfinv(np.clip(res["h"], -0.999, 0.999)) ** 2)).mean(0); s_v = np.exp(-(erfinv(np.clip(res["v"], -0.999, 0.999)) ** 2)).mean(0)
    mu_h = res["ah"]; var_h = np.maximum(res["ah2"] - res["ah"] ** 2, 0.0); mu_v = res["av"]; var_v = np.maximum(res["av2"] - res["av"] ** 2, 0.0)
    W2 = W ** 2
    V0_h = gh ** 2 * W2.sum(0); V0_v = gv ** 2 * W2.sum(1)
    P_h = SQRT2PI * V0_h / np.sqrt(1 + V0_h) / gh; P_v = SQRT2PI * V0_v / np.sqrt(1 + V0_v) / gv
    # Gaussian-field forms per node and per chain: cov(F, m) = (1/g) V sqrt(2/pi) exp(-mu^2 / (2 (1 + V))) / sqrt(1 + V)
    form = lambda mu, Vv, g: (SQRT2PI * Vv / np.sqrt(1 + Vv) * np.exp(-mu ** 2 / (2 * (1 + Vv))) / g[None]).mean(0)
    phi_h_meas = form(mu_h, var_h, gh); phi_v_meas = form(mu_v, var_v, gv)
    Vp_h = gh[None] ** 2 * ((1 - res["v"] ** 2) @ W2); Vp_v = gv[None] ** 2 * ((1 - res["h"] ** 2) @ W2.T)          # (B, N): the source-freezing prediction per chain
    phi_h_pred = form(mu_h, Vp_h, gh); phi_v_pred = form(mu_v, Vp_v, gv)
    out = dict(n_v=n_v, n_h=n_h, Phi_h=float(covh.sum()), Phi_v=float(covv.sum()), P_h=float(P_h.sum()), P_v=float(P_v.sum()),
               Phi_h_meas_form=float(phi_h_meas.sum()), Phi_v_meas_form=float(phi_v_meas.sum()), Phi_h_pred_form=float(phi_h_pred.sum()), Phi_v_pred_form=float(phi_v_pred.sum()),
               q_v=float(q_v.mean()), q_h=float(q_h.mean()), slope_v_mean=float(s_v.mean()), slope_h_mean=float(s_h.mean()),
               exact_slope_h_mean=float(res["slh"].mean()), exact_slope_v_mean=float(res["slv"].mean()),
               var_h_mean=float(var_h.mean()), var_v_mean=float(var_v.mean()), V0_h_mean=float(V0_h.mean()), V0_v_mean=float(V0_v.mean()), Vp_h_mean=float(Vp_h.mean()), Vp_v_mean=float(Vp_v.mean()),
               sigma_lin_raw=res["sigma_lin_raw"], sigma_raw=res["sigma_raw"], flips_per_sweep=res["flips_per_sweep"], dE_h=res["dE_h"],
               lin_h_sum=float(res["linh"].sum(1).mean()), lin_v_sum=float(res["linv"].sum(1).mean()), gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()))
    out["Q"] = out["Phi_v"] - out["Phi_h"]; out["Q0"] = out["P_v"] - out["P_h"]
    out["Q_over_Q0"] = out["Q"] / out["Q0"] if out["Q0"] else float("nan")
    out["Q_meas_form_over_Q0"] = (out["Phi_v_meas_form"] - out["Phi_h_meas_form"]) / out["Q0"] if out["Q0"] else float("nan")
    out["Q_pred_form_over_Q0"] = (out["Phi_v_pred_form"] - out["Phi_h_pred_form"]) / out["Q0"] if out["Q0"] else float("nan")
    out["Phi_h_over_P_h"] = out["Phi_h"] / out["P_h"]; out["Phi_v_over_P_v"] = out["Phi_v"] / out["P_v"]
    out["r_meas"] = out["P_v"] / out["P_h"]
    # the uniform-gain heat read with the layers' MEAN gains (what the recorded sigma_lin divides to): sigma_lin = (beta_v - beta_h) Q for uniform gains
    bl_h = 0.5 * res["L1"] * gh.mean(); bl_v = 0.5 * res["L1"] * gv.mean()
    out["Q_from_sigma_lin_mean_gains"] = res["sigma_lin_raw"] / (bl_v - bl_h) if abs(bl_v - bl_h) > 1e-12 else float("nan")
    # the per-node first-order coefficients c (derivation.md eq. 9): shares p = P / sum P, alpha per node, the squared-coupling weights
    alpha_h = (2 + V0_h) / (2 * (1 + V0_h)); alpha_v = (2 + V0_v) / (2 * (1 + V0_v)); beta = math.pi / 4
    p_h = P_h / P_h.sum(); p_v = P_v / P_v.sum(); r = out["r_meas"]
    wrow = W2 / np.maximum(W2.sum(1, keepdims=True), 1e-300)        # (N_v, N_h): w_ij^2 / sum_j w_ij^2 (the hidden sources of visible node i)
    wcol = W2 / np.maximum(W2.sum(0, keepdims=True), 1e-300)        # w_ij^2 / sum_i w_ij^2 (the visible sources of hidden node j)
    if abs(r - 1) > 1e-9:
        c_h_node = (r * (p_v * alpha_v) @ wrow - beta * p_h) / (r - 1)           # (N_h,)
        c_v_node = (r * beta * p_v - wcol @ (p_h * alpha_h)) / (r - 1)            # (N_v,)
        co = T.coefficients(n_v, n_h)
        out.update(c_h_node_sum_q=float(c_h_node @ q_h), c_v_node_sum_q=float(c_v_node @ q_v), c_h_eff=float(c_h_node @ q_h / max(q_h.sum() / n_h, 1e-12)), c_v_eff=float(c_v_node @ q_v / max(q_v.sum() / n_v, 1e-12)),
                   c_h_uniform=co["c_h"], c_v_uniform=co["c_v"], c_h_node_mean_x_N=float(c_h_node.sum()), c_v_node_mean_x_N=float(c_v_node.sum()),
                   first_order_node=1 - float(c_v_node @ q_v) - float(c_h_node @ q_h), first_order_uniform=1 - co["c_v"] * float(q_v.mean()) - co["c_h"] * float(q_h.mean()),
                   first_order_uniform_shares_r_meas=1 - float(((r * beta * p_v - wcol @ (p_h * alpha_h)) / (r - 1)) @ q_v) - float(((r * (p_v * alpha_v) @ wrow - beta * p_h) / (r - 1)) @ q_h))
        # the share and weight corrections alone (the pattern-independent uniform c with the measured r)
        a_h = float(alpha_h.mean()); a_v = float(alpha_v.mean())
        out.update(c_v_uniform_r_meas=(beta * r - a_h) / (r - 1), c_h_uniform_r_meas=(a_v * r - beta) / (r - 1))
    # the per-node full form (derivation.md eq. 7 with the time-mean slope factors and the per-node source freezing), share-weighted
    fh_node = (Vp_h / V0_h[None]) * np.sqrt((1 + V0_h[None]) / (1 + Vp_h)) * np.exp(-(erfinv(np.clip(res["h"], -0.999, 0.999)) ** 2))
    fv_node = (Vp_v / V0_v[None]) * np.sqrt((1 + V0_v[None]) / (1 + Vp_v)) * np.exp(-(erfinv(np.clip(res["v"], -0.999, 0.999)) ** 2))
    out["Phi_h_full_node_over_P_h"] = float((p_h[None] * fh_node).sum(1).mean()); out["Phi_v_full_node_over_P_v"] = float((p_v[None] * fv_node).sum(1).mean())
    out["Q_full_node_over_Q0"] = (r * out["Phi_v_full_node_over_P_v"] - out["Phi_h_full_node_over_P_h"]) / (r - 1) if abs(r - 1) > 1e-9 else float("nan")
    # the landed plain-mean per-node form (amendment 1 of the heat-law scout) and the uniform full form from the same chain
    V0 = T.V0_BARE
    phv_plain = (1 - out["q_h"]) * math.sqrt((1 + V0) / (1 + V0 * (1 - out["q_h"]))) * out["slope_v_mean"]; phh_plain = (1 - out["q_v"]) * math.sqrt((1 + V0) / (1 + V0 * (1 - out["q_v"]))) * out["slope_h_mean"]
    r_e = T.r_eff(n_v, n_h)
    out["Q_plain_node_over_Q0"] = (r_e * phv_plain - phh_plain) / (r_e - 1) if abs(r_e - 1) > 1e-9 else float("nan")
    # the basis-free ordered energies: the singular values of the chains' cross-covariance <vc hc^T>_c / sqrt(N_v N_h) and the eigenvalues of <vc vc^T>_c / N_v
    vc = res["v"]; hc = res["h"]
    sv_c, ev_c, n_cvh, n_cvv = basis_free_count(vc, hc, n_v, n_h)
    out.update(cvh_sv=sv_c[:N_PAIRS].tolist(), cvv_ev=ev_c[:N_PAIRS].tolist(), n_modes_cvh=n_cvh, n_modes_cvv=n_cvv, cvh_sv_sum=float(sv_c.sum()))
    if U is not None and V is not None:
        # the ordered energies and the exact linearized two-sweep gain along every tracked pair (derivation.md section 4)
        e_all, mv_abs, mh_abs, qv_, qh_, f_exact = ML.ordered_energies(vc, hc, U, V, n_v, n_h)
        out.update(e_tot=float(e_all.sum()), e_top8=float(e_all[:N_PAIRS].sum()), f_exact=float(f_exact), e_pairs=e_all[:N_PAIRS].tolist(), mv_pairs=mv_abs[:N_PAIRS].tolist(), mh_pairs=mh_abs[:N_PAIRS].tolist())
        out["gains"] = pair_gains(W, gh, gv, res["slh"].mean(0), res["slv"].mean(0), U, V, s_v=s_v, s_h=s_h, V0_v=V0_v, V0_h=V0_h, Vp_v=Vp_v.mean(0), Vp_h=Vp_h.mean(0), L1=res["L1"])
    return out


def pair_gains(W, gh, gv, slope_h, slope_v, U, V, s_v=None, s_h=None, V0_v=None, V0_h=None, Vp_v=None, Vp_h=None, L1=None):
    """The two-sweep linear gain along each tracked pair: w_eff (the collapse scout's paramagnetic form, slopes L1/2 g), the Gaussian paramagnetic form
    (slopes L1/2 g / sqrt(1 + V0) per node), and the exact linearization in the ordered background (slopes g sqrt(2/pi) <exp(-a^2/2)> per node), all as
    sqrt(u^T J_v J_h u); the mean-field factorization w_eff sqrt(rho_v rho_h) with the pattern-weighted per-node factors (derivation.md eq. 12); the top
    eigenvalue of the ordered linear map orthogonal to u_1 and its overlap with u_2."""
    L1 = Q.L1_PROBIT
    n_v, n_h = W.shape; K = min(N_PAIRS, U.shape[1], V.shape[1])
    Jh = lambda fh: (fh[:, None] * W.T)              # (N_h, N_v): delta m_h = Jh delta v
    Jv = lambda fv: (fv[:, None] * W)                # (N_v, N_h): delta m_v = Jv delta m_h
    A_para = Jv(0.5 * L1 * gv) @ Jh(0.5 * L1 * gh)
    A_gauss = Jv(0.5 * L1 * gv / np.sqrt(1 + V0_v)) @ Jh(0.5 * L1 * gh / np.sqrt(1 + V0_h))
    A_ord = Jv(SQRT2PI * gv * slope_v) @ Jh(SQRT2PI * gh * slope_h)
    out = dict(weff=[], gauss=[], ord=[], mf_factorized=[], rho_v=[], rho_h=[], rho_v_var=[], rho_h_var=[])
    for k in range(K):
        u = U[:, k]; vk = V[:, k]
        out["weff"].append(math.sqrt(max(float(u @ A_para @ u), 0.0))); out["gauss"].append(math.sqrt(max(float(u @ A_gauss @ u), 0.0))); out["ord"].append(math.sqrt(max(float(u @ A_ord @ u), 0.0)))
        rv = float((u ** 2) @ s_v); rh = float((vk ** 2) @ s_h)                                           # the landed node-weighted slope factors
        rvv = float((u ** 2) @ (s_v * np.sqrt((1 + V0_v) / (1 + Vp_v)))); rhv = float((vk ** 2) @ (s_h * np.sqrt((1 + V0_h) / (1 + Vp_h))))     # with the per-node variance factors
        out["rho_v"].append(rv); out["rho_h"].append(rh); out["rho_v_var"].append(rvv); out["rho_h_var"].append(rhv)
        out["mf_factorized"].append(out["gauss"][-1] * math.sqrt(max(rvv * rhv, 0.0)))
    # the ordered map's leading direction orthogonal to u_1
    P1 = np.eye(n_v) - np.outer(U[:, 0], U[:, 0])
    M = P1 @ A_ord @ P1; M = 0.5 * (M + M.T)
    ev, evec = np.linalg.eigh(M); top = int(np.argmax(ev))
    out["ord_top_orth_u1"] = math.sqrt(max(float(ev[top]), 0.0)); out["ord_top_orth_u1_overlap_u2"] = float(abs(evec[:, top] @ U[:, 1])) if U.shape[1] > 1 else None
    ev0, evec0 = np.linalg.eigh(0.5 * (A_ord + A_ord.T)); t0 = int(np.argmax(ev0))
    out["ord_top"] = math.sqrt(max(float(ev0[t0]), 0.0)); out["ord_top_overlap_u1"] = float(abs(evec0[:, t0] @ U[:, 0]))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the rows: the heat-law Run with the per-node record, W snapshots at the departures, and the companion chain every k-th checkpoint
# ---------------------------------------------------------------------------------------------------------------------
class NodeRun(ML.Run):
    def __init__(self, *args, companion_every=1, **kw):
        super().__init__(*args, **kw)
        self.companion_every = int(companion_every); self._n_chi = 0; self._departed = set()
        self.node_rec = []; self.snaps = []
        self.config["mnist_law_2"] = dict(companion_every=self.companion_every, rate_factor=RATE_FACTOR, centered=bool(C.DATASETS[self.dataset].get("centered", False)),
                                          preprocessing=("centered (declared, this scout only)" if C.DATASETS[self.dataset].get("centered") else "landed binarization"), node_record=True, snapshots="init, pair departures, end")
        jdump(self.config, self.dir / "config.json")
        self._snap(0, "init")

    def _snap(self, step, why):
        m = self.model
        self.snaps.append(dict(step=int(step), why=why, W=m.W.detach().cpu().numpy().copy(), a=m.a.detach().cpu().numpy().copy(), b=m.b.detach().cpu().numpy().copy()))

    def chi_and_tau(self, U, k, V=None):
        m = self.model; S = self.setting; Bn = S["chi_chains"]; n = S["chi_sweeps"]; burn = n // 4
        ch = self.chain()
        seed = 777 + self.seed
        gen = torch.Generator().manual_seed(seed)
        idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
        v0 = (self.X[idx].double() / self.half)
        K = min(N_PAIRS, U.shape[1], V.shape[1])
        Uk = torch.tensor(U[:, :K], dtype=torch.float64); Vk = torch.tensor(V[:, :K], dtype=torch.float64)
        t0 = time.time()
        rec = Q.run_chain(ch, v0, n, gen, dirs_v=Uk, dirs_h=Vk, chain_means_from=burn)
        out = self._moments(rec.mv[:, :, :k] / self.n_v, burn, k, self.n_v)
        out["hidden"] = self._moments(rec.mh[:, :, :k] / self.nh, burn, k, self.nh)
        ent = Q.entropy_summary(rec, burn, self.n_v + self.nh)
        extra = {f"sig_{kk}": vv for kk, vv in ent.items()}
        flips = Q.flips_per_sweep(ent, self.n_v, self.nh)
        extra.update(flips_per_sweep=flips, sig_per_flip=ent["sigma_cv"] / flips if flips > 0 else float("nan"),
                     sig_lin_per_flip=ent["sigma_lin_cv"] / flips if flips > 0 else float("nan"), heat_per_flip=ent["dE_h"] / flips if flips > 0 else float("nan"))
        vc = rec.v_cmean.numpy(); hc = rec.h_cmean.numpy()
        e_all, mv_abs, mh_abs, q_v, q_h, f_exact = ML.ordered_energies(vc, hc, U, V, self.n_v, self.nh)
        extra.update(e_tot=float(e_all.sum()), e_top8=float(e_all[:K].sum()), eabs_top8=float((mv_abs[:K] * mh_abs[:K]).sum()), e_abs_all=float(np.abs(e_all).sum()),
                     q_v=q_v, q_h=q_h, f_exact=f_exact,
                     f_top8=(self.n_v * float((mv_abs[:K] ** 2).sum()) + self.nh * float((mh_abs[:K] ** 2).sum())) / (self.n_v + self.nh),
                     n_pairs_all=int(e_all.size), e_rank=int(np.argsort(-np.abs(e_all))[0]) + 1)
        weff = C.effective_coupling(m, U, K, self.is_rbm, S["beta_paper"])
        Mv = rec.mv[burn:]; Mh = rec.mh[burn:]
        for j in range(K):
            xv = Mv[:, :, j]; xh = Mh[:, :, j]
            mabs_v = float(np.abs(xv.mean(0)).mean()); mabs_h = float(np.abs(xh.mean(0)).mean())
            extra[f"e_p{j + 1}"] = float(e_all[j]); extra[f"eabs_p{j + 1}"] = float(mv_abs[j] * mh_abs[j])
            extra[f"mv_p{j + 1}"] = float(mv_abs[j]); extra[f"mh_p{j + 1}"] = float(mh_abs[j])
            extra[f"chi_p{j + 1}"] = float(xv.var()); extra[f"chiabs_p{j + 1}"] = float((xv ** 2).mean() - mabs_v ** 2)
            extra[f"chih_p{j + 1}"] = float(xh.var()); extra[f"chiabsh_p{j + 1}"] = float((xh ** 2).mean() - mabs_h ** 2)
            extra[f"weff_p{j + 1}"] = weff[j]
        sl_v = np.exp(-(erfinv(np.clip(vc, -0.999, 0.999)) ** 2)); sl_h = np.exp(-(erfinv(np.clip(hc, -0.999, 0.999)) ** 2))
        slv = sl_v.mean(0); slh = sl_h.mean(0)
        extra.update(slope_v_mean=float(slv.mean()), slope_h_mean=float(slh.mean()))
        for j in range(K):
            extra[f"rhov_p{j + 1}"] = float((U[:, j] ** 2) @ slv); extra[f"rhoh_p{j + 1}"] = float((V[:, j] ** 2) @ slh)
        gh = ch.gain_h(); gv = ch.gain_v()
        extra.update(gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()), gain_h_cv=float(gh.std() / gh.mean()) if gh.numel() > 1 else 0.0,
                     gain_v_cv=float(gv.std() / gv.mean()) if gv.numel() > 1 else 0.0, beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()))
        if isinstance(ch, Q.CircuitChain):
            extra.update(M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        # the basis-free ordered energies (this task, amendment 2): the singular values of the chains' cross-covariance <vc hc^T>_c / sqrt(N_v N_h) (their sum
        # bounds e_tot from above, with equality when W's singular pairs carry the ordered state; the number above E_ON counts the ordered modes without
        # the rank-crossing artifact of near-degenerate pairs) and the eigenvalues of <vc vc^T>_c / N_v
        sv_c, ev_c, n_cvh, n_cvv = basis_free_count(vc, hc, self.n_v, self.nh)
        for j in range(K):
            extra[f"cvh_sv{j + 1}"] = float(sv_c[j]) if j < sv_c.size else float("nan"); extra[f"cvv_ev{j + 1}"] = float(ev_c[j]) if j < ev_c.size else float("nan")
        extra.update(cvh_sv_sum=float(sv_c.sum()), n_modes_cvh=n_cvh, n_modes_cvv=n_cvv)
        # the per-node record (this task): per-node frozen fractions and slope factors of both layers from the chains' time means
        self.node_rec.append(dict(step=int(self._step), q_v=(vc ** 2).mean(0).astype(np.float32), q_h=(hc ** 2).mean(0).astype(np.float32), s_v=slv.astype(np.float32), s_h=slh.astype(np.float32),
                                  mabs_v=np.abs(vc).mean(0).astype(np.float32), mabs_h=np.abs(hc).mean(0).astype(np.float32)))
        # W snapshots at the departures (this task): the first chi checkpoint at which a tracked pair's |e_k| exceeds E_ON
        for j in range(K):
            if j + 1 not in self._departed and abs(float(e_all[j])) > E_ON:
                self._departed.add(j + 1); self._snap(self._step, f"departure_p{j + 1}")
        # the uniform-gain companion chain every k-th chi checkpoint (the heat-law scout's amendment 3)
        if isinstance(ch, Q.CircuitChain) and (self._n_chi % self.companion_every == 0):
            t1 = time.time()
            chu = Q.ProbitChain(ch.W, ch.a, ch.b, g_h=math.sqrt(ch.beta * self.n_v) / float(ch.M_h().mean()), g_v=math.sqrt(ch.beta * self.nh) / float(ch.M_v().mean()))
            genu = torch.Generator().manual_seed(seed)
            recu = Q.run_chain(chu, v0, n, genu, dirs_v=Uk[:, :1], dirs_h=Vk[:, :1], chain_means_from=burn)
            entu = Q.entropy_summary(recu, burn, self.n_v + self.nh)
            fu = Q.flips_per_sweep(entu, self.n_v, self.nh)
            vcu = recu.v_cmean.numpy(); hcu = recu.h_cmean.numpy()
            eu = ((vcu @ U / math.sqrt(self.n_v)) * (hcu @ V / math.sqrt(self.nh))).mean(0)
            qvu = float((vcu ** 2).sum(1).mean() / self.n_v); qhu = float((hcu ** 2).sum(1).mean() / self.nh)
            extra.update(unif_sigma_per_spin=entu["sigma_per_spin"], unif_sigma_per_spin_se=entu["sigma_per_spin_se"], unif_lin_cv=entu["sigma_lin_cv"], unif_nl_cv=entu["sigma_nl_cv"],
                         unif_dE_h=entu["dE_h"], unif_flips=fu, unif_e_tot=float(eu.sum()), unif_e_p1=float(eu[0]), unif_q_v=qvu, unif_q_h=qhu, unif_f_exact=(self.n_v * qvu + self.nh * qhu) / (self.n_v + self.nh),
                         unif_chi_p1=float(recu.mv[burn:, :, 0].var()), unif_g_h=chu.g_h, unif_g_v=chu.g_v, t_unif=time.time() - t1)
        self._n_chi += 1
        extra.update(w_norm=float(m.W.detach().norm()), a_norm=float(m.a.detach().norm()), b_norm=float(m.b.detach().norm()), t_rec=time.time() - t0)
        self._extra = extra
        return out

    def checkpoint(self, step):
        self._step = int(step)
        return super().checkpoint(step)

    def save(self):
        super().save()
        if self.node_rec:
            np.savez_compressed(self.dir / "node.npz", step=np.array([r["step"] for r in self.node_rec]), **{k: np.stack([r[k] for r in self.node_rec]) for k in ("q_v", "q_h", "s_v", "s_h", "mabs_v", "mabs_h")})
        if self.snaps:
            np.savez_compressed(self.dir / "snaps.npz", step=np.array([s["step"] for s in self.snaps]), why=np.array([s["why"] for s in self.snaps]),
                                **{f"W_{i}": s["W"] for i, s in enumerate(self.snaps)}, **{f"a_{i}": s["a"] for i, s in enumerate(self.snaps)}, **{f"b_{i}": s["b"] for i, s in enumerate(self.snaps)})

    def train(self):
        super().train()
        self._snap(self.steps, "end"); self.save()


def make_run(shape, arm, seed, steps=None, tag="", setting=None, every=25, chi_schedule=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, steps=steps or STEPS2, chi_schedule=chi_schedule)
    return NodeRun(ds, arm, nh, seed, "cpu", S, rates(), steps=steps or STEPS2, tag=tag, every=every, companion_every=COMPANION_EVERY.get(nh, 1))


def row_list(part=None):
    """The plan's rows (declared.json plan.rows when present, else the module's default)."""
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    rows = d.get("plan", {}).get("rows")
    if rows:
        return [tuple(r) for r in rows if part is None or r[3] == part]
    return []


def cmd_rows(a):
    print("\n".join(f"{s} {arm} {k} {tag}" for s, arm, k, tag in row_list()))


def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_bench(a):
    out = {}
    for shape in a.shapes:
        for arm in a.arms:
            ds, nh = shape_of(shape)
            S = run_setting(ds, nh, steps=a.steps, chi_schedule=[(a.steps, 10)])
            r = NodeRun(ds, arm, nh, 0, "cpu", S, rates(), steps=a.steps, tag="bench", every=10, companion_every=COMPANION_EVERY.get(nh, 1))
            t = time.time(); r.train(); dt = time.time() - t
            rec = [m["t_rec"] for m in r.metrics if "t_rec" in m]; n_chi = len(rec)
            per_ck = float(np.mean(rec)); per_upd = (dt - sum(rec)) / a.steps
            n_full = sum((u - (CHI_SCHEDULE2[i - 1][0] if i else 0)) // e for i, (u, e) in enumerate(CHI_SCHEDULE2))
            est = (per_upd * STEPS2 + per_ck * n_full) / 60
            out[f"{shape}_{arm}"] = dict(seconds=dt, steps=a.steps, n_chi=n_chi, per_checkpoint_s=per_ck, per_update_s=per_upd, n_checkpoints_full=int(n_full), est_full_row_min=est)
            print(shape, arm, f"{dt:.1f} s: {per_upd * 1e3:.1f} ms per update, {per_ck:.2f} s per checkpoint, full row about {est:.0f} min")
    p = ROOT / "bench.json"; old = jload(p) if p.exists() else {}; old.update(out); jdump(old, p)


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the replay reader on the landed rows
# ---------------------------------------------------------------------------------------------------------------------
class ReplayRun(ML.Run):
    """A landed heat-law row rebuilt under this root (tag replay) whose chi checkpoints consume the landed draw without running the chain, except at
    `full_at`, where the landed chain runs bit for bit (the identity check) and the node-level chain beside it from the same start states and seed."""

    def __init__(self, *args, full_at=(), **kw):
        super().__init__(*args, **kw)
        self.full_at = set(int(s) for s in full_at); self.part1 = {}

    def checkpoint(self, step):
        self._step = int(step)
        return super().checkpoint(step)

    def chi_and_tau(self, U, k, V=None):
        if self._step in self.full_at:
            # the landed draw and chain, then the node chain from the same v0 and seed
            rng_state = self.rng.bit_generator.state
            out = ML.Run.chi_and_tau(self, U, k, V)
            self.rng.bit_generator.state = rng_state
            Bn = self.setting["chi_chains"]; n = self.setting["chi_sweeps"]; burn = n // 4
            idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
            v0 = (self.X[idx].double() / self.half)
            ch = self.chain(); gen = torch.Generator().manual_seed(777 + self.seed)
            t0 = time.time()
            res = node_chain(ch, v0, n, gen, burn)
            summ = node_summary(res, ch, U=U, V=V)
            summ["t_node"] = time.time() - t0
            summ["recorded"] = {kk: self._extra.get(kk) for kk in ("sig_sigma_lin", "sig_sigma", "sig_sigma_lin_cv", "sig_sigma_per_spin", "e_tot", "q_v", "q_h", "f_exact", "flips_per_sweep", "slope_v_mean", "slope_h_mean",
                                                                   "unif_lin_cv", "unif_sigma_per_spin", "unif_e_tot", "beta_lin_h", "beta_lin_v", "sig_dE_h", "rhov_p1", "rhoh_p1", "rhov_p2", "rhoh_p2", "weff_p1", "weff_p2", "e_p1", "e_p2", "mv_p1", "mh_p1", "mv_p2", "mh_p2")}
            summ["identity"] = dict(sigma_lin_raw_diff=summ["sigma_lin_raw"] - self._extra["sig_sigma_lin"], sigma_raw_diff=summ["sigma_raw"] - self._extra["sig_sigma"],
                                    flips_diff=summ["flips_per_sweep"] - self._extra["flips_per_sweep"], e_tot_diff=summ["e_tot"] - self._extra["e_tot"], q_v_diff=summ["q_v"] - self._extra["q_v"])
            self.part1[self._step] = dict(summary=summ, W=ch.W.numpy().copy(), a=ch.a.numpy().copy(), b=ch.b.numpy().copy(), U=U[:, :N_PAIRS].copy(), V=V[:, :N_PAIRS].copy(), vc=res["v"].copy(), hc=res["h"].copy(),
                                          node=dict(q_v=(res["v"] ** 2).mean(0), q_h=(res["h"] ** 2).mean(0), s_v=np.exp(-(erfinv(np.clip(res["v"], -0.999, 0.999)) ** 2)).mean(0), s_h=np.exp(-(erfinv(np.clip(res["h"], -0.999, 0.999)) ** 2)).mean(0),
                                                    Phi_h=(res["Fmh"] - res["Fh"] * res["mh"]).mean(0), Phi_v=(res["Fmv"] - res["Fv"] * res["mv"]).mean(0), var_h=np.maximum(res["ah2"] - res["ah"] ** 2, 0).mean(0),
                                                    var_v=np.maximum(res["av2"] - res["av"] ** 2, 0).mean(0), mu_h=res["ah"].mean(0), mu_v=res["av"].mean(0), exact_slope_h=res["slh"].mean(0), exact_slope_v=res["slv"].mean(0)))
            return out
        Bn = self.setting["chi_chains"]
        self.rng.choice(self.X.shape[0], Bn, replace=True)                     # the landed checkpoint's one draw
        self._extra = {}
        kk = k
        nan = [float("nan")] * kk
        out = {key: list(nan) for key in ("chi", "tau", "mabs", "binder", "mmean", "m2", "m4", "chiabs")}
        out["hidden"] = {key: list(nan) for key in out}
        return out

    def operating_points(self):
        return {} if self._step not in self.full_at else super().operating_points()


def landed_rows(off_diagonal_only=True, arm="paper"):
    A = jload(LANDED / "analysis.json")["rows"]
    out = []
    for rid, r in sorted(A.items()):
        if r["arm"] != arm or (off_diagonal_only and r["n_v"] == r["nh"]):
            continue
        out.append((rid, r))
    return out


def cmd_part1(a):
    """Replay the landed off-diagonal circuit rows to the init, the second pair's departure and the end; run the node chain there; store the per-node
    summaries (part1/<id>.json) and arrays (part1/<id>.npz, untracked)."""
    (ROOT / "part1").mkdir(parents=True, exist_ok=True)
    rows = landed_rows(off_diagonal_only=not a.diagonal)
    if a.diagonal:
        rows = [(rid, r) for rid, r in rows if r["n_v"] == r["nh"]]
    if a.ids:
        rows = [(rid, r) for rid, r in rows if rid in a.ids]
    for rid, r in rows:
        outp = ROOT / "part1" / f"{rid}.json"
        if outp.exists() and not a.fresh:
            print("exists", rid); continue
        shape = r["shape"]; seed = r["seed"]
        on = r["onsets"]
        targets = [0, int(r["steps"])]
        dep2 = on[1]["dep_step"] if len(on) > 1 and on[1].get("departed") else None
        if dep2 is not None:
            targets.append(int(dep2))
        ds, nh = ML.shape_of(shape)
        S = ML.run_setting(ds, nh, steps=int(r["steps"]), chi_schedule=ML.CHI_SCHEDULE)
        run = ReplayRun(ds, "paper", nh, seed, "cpu", S, ML.get_rates(), steps=int(r["steps"]), tag="replay", every=25, full_at=targets)
        t0 = time.time(); log(run.dir, f"replay {rid} targets {sorted(targets)}")
        run.t0 = time.time()
        run.checkpoint(0)
        for step in range(1, run.steps + 1):
            run.update()
            if step % run.every == 0 or step == run.steps or run.chi_due(step):
                run.checkpoint(step)
        # the identity of the replayed training against the landed metrics: sv1 and weff_u1 at the targets
        M, cfg = C.load_run(LANDED / "runs" / rid)
        ident = {}
        for s in sorted(targets):
            i = int(np.where(M["step"] == s)[0][0]); j = [k for k, m in enumerate(run.metrics) if m["step"] == s][0]
            ident[str(s)] = dict(sv1_landed=float(M["sv1"][i]), sv1_replay=float(run.metrics[j]["sv1"]), weff1_landed=float(M["weff_u1"][i]), weff1_replay=float(run.metrics[j]["weff_u1"]),
                                 sig_lin_landed=float(M["sig_sigma_lin"][i]), e_tot_landed=float(M["e_tot"][i]), q_v_landed=float(M["q_v"][i]))
        rec = dict(id=rid, shape=shape, seed=seed, n_v=r["n_v"], nh=r["nh"], targets=sorted(targets), dep2_step=dep2, seconds=time.time() - t0, training_identity=ident,
                   summaries={str(s): run.part1[s]["summary"] for s in targets})
        jdump(rec, outp)
        np.savez_compressed(ROOT / "part1" / f"{rid}.npz", **{f"{s}_{k}": v for s in targets for k, v in run.part1[s].items() if k != "summary" and k != "node"},
                            **{f"{s}_node_{k}": v for s in targets for k, v in run.part1[s]["node"].items()})
        idn = rec["summaries"][str(run.steps)]["identity"]
        print(rid, f"{rec['seconds']:.0f}s", "identity at end: sigma_lin diff", f"{idn['sigma_lin_raw_diff']:.2e}", "e_tot diff", f"{idn['e_tot_diff']:.2e}",
              "Q/Q0 node", f"{rec['summaries'][str(run.steps)]['Q_over_Q0']:.3f}", "pred", f"{rec['summaries'][str(run.steps)]['Q_pred_form_over_Q0']:.3f}", "full_node", f"{rec['summaries'][str(run.steps)]['Q_full_node_over_Q0']:.3f}")


def part1_diagonal_counts():
    """The diagonal landed rows' basis-free counts at pair 2's departure and the end (from part1/<id>.json when replayed)."""
    out = {}
    for rid, r in landed_rows(off_diagonal_only=False):
        if r["n_v"] != r["nh"]:
            continue
        p = ROOT / "part1" / f"{rid}.json"
        if not p.exists():
            continue
        rec = jload(p); out[rid] = {s: dict(n_modes_cvh=v.get("n_modes_cvh"), cvh_sv=(v.get("cvh_sv") or [])[:4], e_pairs=(v.get("e_pairs") or [])[:4], e_tot=v.get("e_tot"), q_v=v.get("q_v"), q_h=v.get("q_h"), identity=v.get("identity")) for s, v in rec["summaries"].items()}
    return out


def part1_forms():
    """Part 1 (b): the forms fitted the heat-law scout's way along every landed off-diagonal circuit row from its stored series (series.json): the measured
    k_e, the fitted k of the uniform full form, of the plain-mean per-node form and of the first-order form, the secant at the first checkpoint with
    e >= 0.2, the local first-order prediction there, and the forms' endpoints."""
    out = {}
    for rid, r in landed_rows():
        S, _M, _cfg = ML.series_of(LANDED / "runs" / rid); n_v, n_h = r["n_v"], r["nh"]
        y = S["lin"] / S["lin"][0]; e = S["e_tot"]; st = S["step"]
        mv = S["mv"]; mh = S["mh"]
        full = T.heat_formula(mv, mh, n_v, n_h); lin1 = T.heat_linear(mv, mh, n_v, n_h)
        V0 = T.V0_BARE; rr = T.r_eff(n_v, n_h)
        phv = (1 - S["q_h"]) * np.sqrt((1 + V0) / (1 + V0 * (1 - S["q_h"]))) * S["slope_v_mean"]; phh = (1 - S["q_v"]) * np.sqrt((1 + V0) / (1 + V0 * (1 - S["q_v"]))) * S["slope_h_mean"]
        node = (rr * phv - phh) / (rr - 1)
        co = T.coefficients(n_v, n_h); first_q = 1 - co["c_v"] * S["q_v"] - co["c_h"] * S["q_h"]
        k_meas = T.fit_k(e, y); k_full = T.fit_k(e, full); k_node = T.fit_k(e, node); k_lin = T.fit_k(e, lin1); k_firstq = T.fit_k(e, first_q)
        i2, sec_val = secant_at(e, y)
        sec = dict(index=i2, step=int(st[i2]), e=float(e[i2]), y=float(y[i2]), secant=sec_val, first_order_q=float(first_q[i2]), first_order_secant=float((1 - first_q[i2]) / e[i2]),
                   full_secant=float((1 - full[i2]) / e[i2]) if np.isfinite(full[i2]) else None, node_secant=float((1 - node[i2]) / e[i2])) if i2 is not None else None
        # the fraction of checkpoints past 0.9 of the end ordered energy (the fit's weight)
        frac_sat = float((e >= 0.9 * e[-1]).mean())
        out[rid] = dict(shape=r["shape"], seed=r["seed"], n_v=n_v, nh=n_h, k_e_measured=k_meas["k"], rms_measured=k_meas["rms"], k_full_uniform=k_full["k"], rms_full_vs_meas=float(np.sqrt(np.nanmean((full - y) ** 2))),
                        k_node_plain=k_node["k"], rms_node_vs_meas=float(np.sqrt(np.mean((node - y) ** 2))), k_first_order_m=k_lin["k"], k_first_order_q=k_firstq["k"],
                        end=dict(meas=float(y[-1]), full=float(full[-1]), node=float(node[-1]), first_q=float(first_q[-1]), e=float(e[-1])), secant_0p2=sec, frac_checkpoints_saturated=frac_sat,
                        k_e_onset_pred=co["k_e_onset"], k_e_sat_pred=co["k_e_saturated"], local_slope_e_0p03_0p3=float(-np.polyfit(e[(e > 0.03) & (e < 0.3)], y[(e > 0.03) & (e < 0.3)], 1)[0]) if ((e > 0.03) & (e < 0.3)).sum() > 3 else None,
                        n_checkpoints_e_below_0p3=int(((e > 0.03) & (e < 0.3)).sum()))
    return out


def part1_summarize():
    """Collect part1/<id>.json plus the stored-series forms into part1.json and tables_part1.md; the clauses of declared.json part1 read."""
    forms = part1_forms()
    rows = {}
    for p in sorted((ROOT / "part1").glob("*.json")):
        if p.name == "part1.json":
            continue
        rows[p.stem] = jload(p)
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    A = jload(LANDED / "analysis.json")["rows"]
    table = []
    for rid, f in forms.items():
        r = rows.get(rid); e = r["summaries"][str(A[rid]["steps"])] if r else None
        d2 = (r["summaries"][str(r["dep2_step"])] if (r and r.get("dep2_step") is not None) else None)
        win = [w for w in A[rid]["features"]["windows"] if w.get("pair") == 2]
        kink2 = win[0].get("kink_w") if win and win[0].get("status") == "ok" else None
        o2 = A[rid]["onsets"][1] if len(A[rid]["onsets"]) > 1 else {}
        table.append(dict(id=rid, shape=f["shape"], seed=f["seed"], k_meas=f["k_e_measured"], k_full=f["k_full_uniform"], k_node_plain=f["k_node_plain"], k_first_q=f["k_first_order_q"],
                          end_meas=f["end"]["meas"], end_full=f["end"]["full"], end_node_plain=f["end"]["node"], frac_sat=f["frac_checkpoints_saturated"], secant=f["secant_0p2"],
                          node_end=(dict(Q=e["Q_over_Q0"], Q_meas_form=e["Q_meas_form_over_Q0"], Q_pred_form=e["Q_pred_form_over_Q0"], Q_full_node=e["Q_full_node_over_Q0"], Q_plain=e["Q_plain_node_over_Q0"],
                                         first_node=e.get("first_order_node"), first_uniform=e.get("first_order_uniform"), c_v_eff=e.get("c_v_eff"), c_h_eff=e.get("c_h_eff"), c_v_uniform=e.get("c_v_uniform"), c_h_uniform=e.get("c_h_uniform"),
                                         r_meas=e["r_meas"], Phi_v_over_P=e["Phi_v_over_P_v"], Phi_h_over_P=e["Phi_h_over_P_h"], identity=e["identity"], e_tot=e["e_tot"], q_v=e["q_v"], q_h=e["q_h"],
                                         n_modes_cvh=e.get("n_modes_cvh"), cvh_sv=e.get("cvh_sv"), e_pairs=e.get("e_pairs"), var_over_V0_h=e["var_h_mean"] / e["V0_h_mean"], var_over_V0_v=e["var_v_mean"] / e["V0_v_mean"],
                                         Q_init=r["summaries"]["0"]["Q_over_Q0"], Q_end_over_init=e["Q_over_Q0"] / r["summaries"]["0"]["Q_over_Q0"],
                                         forms_over_init=dict(meas_var=e["Q_meas_form_over_Q0"] / r["summaries"]["0"]["Q_meas_form_over_Q0"], src_freeze=e["Q_pred_form_over_Q0"] / r["summaries"]["0"]["Q_pred_form_over_Q0"],
                                                              full_node=e["Q_full_node_over_Q0"] / r["summaries"]["0"]["Q_full_node_over_Q0"], plain=e["Q_plain_node_over_Q0"] / r["summaries"]["0"]["Q_plain_node_over_Q0"])) if e else None),
                          dep2=(dict(step=r["dep2_step"], kink_w_landed=kink2, chi_peak_w=o2.get("chi_peak_weff"), onset_node_landed=o2.get("onset_pred_node"), onset_uniform_landed=o2.get("onset_pred_weff"),
                                     weff2=d2["gains"]["weff"][1], gauss2=d2["gains"]["gauss"][1], ord2=d2["gains"]["ord"][1], mf2=d2["gains"]["mf_factorized"][1], rho_v2=d2["gains"]["rho_v_var"][1], rho_h2=d2["gains"]["rho_h_var"][1],
                                     onset_node_var=1.0 / math.sqrt(max(d2["gains"]["rho_v_var"][1] * d2["gains"]["rho_h_var"][1], 1e-12)), onset_node_var_gauss=1.076 / math.sqrt(max(d2["gains"]["rho_v_var"][1] * d2["gains"]["rho_h_var"][1], 1e-12)),
                                     weff1=d2["gains"]["weff"][0], ord1=d2["gains"]["ord"][0], ord_top_orth_u1=d2["gains"]["ord_top_orth_u1"], overlap_u2=d2["gains"]["ord_top_orth_u1_overlap_u2"], e_p2=d2["e_pairs"][1], Q=d2["Q_over_Q0"], Q_pred_form=d2["Q_pred_form_over_Q0"], Q_full_node=d2["Q_full_node_over_Q0"],
                                     n_modes_cvh=d2.get("n_modes_cvh"), cvh_sv=d2.get("cvh_sv"), e_pairs=d2.get("e_pairs"), n_modes_cvh_end=(e.get("n_modes_cvh") if e else None), cvh_sv_end=(e.get("cvh_sv") if e else None)) if d2 else None)))
    jdump(dict(forms=forms, node_rows=rows, table=table, n_rows=len(table), diagonal_counts=part1_diagonal_counts()), ROOT / "part1" / "part1.json")
    return table


# ---------------------------------------------------------------------------------------------------------------------
# declare, amend, coord, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists", p); return
    d = jload(Path(a.file))
    d["declared_at"] = utcnow()
    jdump(d, p); print("declared", p)


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    note = dict(at=utcnow(), note=a.note, applies_to=a.applies_to)
    if a.file:
        note["content"] = jload(Path(a.file))
        for k, v in note["content"].items():
            d[k] = v
    d.setdefault("amendments", []).append(note)
    jdump(d, ROOT / "declared.json"); print("amended", len(d["amendments"]))


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_mnist_law_2_agent",
             task="clln-edges E4 (task clln-e4-rkm-mnist-law-2): the per-node heat law, centered MNIST at the 0.1x rate and the landed data at the 0.1x rate; CPU only, two single-thread torch lanes on logical cores 15 and 16, no GPU process",
             proc_pattern="e4_rkm_mnist_law_2.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8, note="the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores 15 and 16 (coordinator's brief); nothing on 9-11, 25-27 (the 28x28 replica), 0, 2, 3, 5, 17, 18 (effort 2), 4, 6, 7, 8, 12, 13, 14, 22, 23, 24 (the sibling RKM scouts), 28, 29 (a landing)"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM heat law on real data with many ordering modes; rows costed in results/e4_rkm_mnist_law_2/bench.json")
    jdump(d, COORD); print("coord", COORD)


def finished_rows():
    return ML.finished_rows(ROOT)


def cmd_status(a):
    done = finished_rows(); live = [p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" not in open(p).read()]
    print(f"done {len(done)} {[d.name for d in done]} live {len(live)} {live}")
    for d in done + [ROOT / "runs" / l for l in live]:
        lines = [l for l in open(d / "log.txt").read().splitlines() if "step" in l]
        if lines:
            print(" ", d.name, lines[-1][:200])


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["m7c_h196"]); p.add_argument("--arms", nargs="+", default=["paper"]); p.add_argument("--steps", type=int, default=200)
    p = sub.add_parser("declare"); p.add_argument("--file", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default=""); p.add_argument("--file", default=None)
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", default="paper"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=None)
    p.add_argument("--tag", default=""); p.add_argument("--fresh", action="store_true")
    p = sub.add_parser("part1"); p.add_argument("--ids", nargs="*", default=None); p.add_argument("--fresh", action="store_true"); p.add_argument("--summarize", action="store_true"); p.add_argument("--diagonal", action="store_true")
    sub.add_parser("rows"); sub.add_parser("status")
    p = sub.add_parser("coord"); p.add_argument("--cores", type=int, default=2)
    sub.add_parser("analyze"); sub.add_parser("figures")
    a = ap.parse_args(argv)
    if a.cmd == "part1":
        if a.summarize:
            t = part1_summarize(); print(json.dumps(t[:1], indent=1, default=float)); print("rows", len(t)); return
        return cmd_part1(a)
    if a.cmd in ("analyze", "figures"):
        from experiments import e4_rkm_mnist_law_2_analysis as AN
        return (AN.cmd_analyze if a.cmd == "analyze" else AN.cmd_figures)(a)
    return {"data": cmd_data, "bench": cmd_bench, "declare": cmd_declare, "amend": cmd_amend, "run": cmd_run, "rows": cmd_rows, "coord": cmd_coord, "status": cmd_status}[a.cmd](a)


if __name__ == "__main__":
    main()
