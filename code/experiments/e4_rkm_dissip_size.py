"""Task clln-e4-rkm-dissip-size: the size and seed reach of the dissipation thread's training-row readings (docs/E4_PHASE.md Parts V, X, AH, AL,
AP) and of the static critical rounding, for the Letter's size-reach panel (coordinator's adversarial review of 2026-10-29, item 3).

Built on the dissipation scout's driver (experiments/e4_rkm_dissipation.py: the non-equilibrium Run with the recording chain, sigma_lin, the flips,
the ordered energies) and the detector scout's (experiments/e4_rkm_detector.py: det_chain with the flip-weighted comparator inputs q_v and q_h,
the cumulative two-segment fit, the static scans with the field accumulators), whose machinery `install()` moves to this task's root.

Parts (results under results/e4_rkm_dissip_size/):
  Part 1  the size ladder of the training-row readings on the thread's ratio-4 pair both ways: (500, 2000) and (2000, 500) at N 1000, (1000, 4000)
          and (4000, 1000) at N 2000, three seeds each, the circuit (arm `paper`) with the matched probit RBM (`rbm_t`, Part T) beside it on seed 0;
          (2000, 8000) and (8000, 2000) at N 4000, one seed each, circuit only. The Bachtis-grid protocol of Part P at 0.1x the collapse scout's
          rates with the chi series dense through the first transition (every 5 updates through the rise, every 20 elsewhere; the window from a
          pilot per N 1000 shape, scaled by N^-1/2 to the larger sizes). Per row at every chi checkpoint: Part V's recording (sigma per sweep with its
          halves and linearized part, the flips, |m| along the modes and the planted mode, the alignment and step columns), Part AH's det_chain
          readings (q_v, q_h, the flip counts, the within-chain chi, the fluctuation heats Phi_v, Phi_h and the bulk variances), and from the chains'
          per-node time means the sign-aware ordered energy of every tracked singular pair (Part AL's e_k), the exact spin-weighted frozen fraction
          (Part AF rule ii) and the basis-free count on the cross-covariance (Part AL rule i, Part AP).
          Readings per row: the kink of sigma against w_eff along u1 by the two-segment fit over the dissipation scout's window with the slope-factor
          clause (Part AH rule ii), its distance below the first local chi peak (Part S rule v) and above the onset, the after- and before-slopes in
          sigma_init per unit w_eff, the heat law's k_e by the secant at the first checkpoint with e_tot at or above 0.2 (Part AL rule ii) and the
          whole-row least squares beside it, the flips law's k_f on f_exact; every fit on the dense series and on its cadence-20 subsample.
  Part 2  the critical rounding on a fine static grid: Part AH's static scans (the per-layer fluctuation-heat rises and the heat's dip below the
          mean-field form) re-read on a 0.005 grid across the dip at N 400, 1000 and 2000 on the ratio-4 pair (two realizations at N 400 and 1000,
          one at 2000), the planted instances guarded above the realization's bulk edge (Part AO rule iii), the chains as Part AH's `static` runs
          them; the exponents of the dip's depth and half width against N with standard errors, against the 0.02-grid reading 6.7 N^(-0.74).
  Part 3  the Letter's panel: one table and two figures (the training-row readings against N on both shapes with their prediction lines; the
          static dip's depth and width against N).
  bench, data, declare, amend, pilot, schedule, run, static, queue, lane, analyze, figures, coord, status.
"""
from __future__ import annotations

import argparse
import csv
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
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_detector as Det  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_dissipation as D  # noqa: E402
from experiments import e4_rkm_dissip_theory as T  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_dissip_size"
ROOT = results_dir(EXP)
DET_ROOT = results_dir("e4_rkm_detector")
DISS_ROOT = results_dir("e4_rkm_dissipation")
NONEQ_ROOT = results_dir("e4_rkm_noneq")
COORD = Path("coord/clln_edges_rkm_dissip_size_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
CORES = [7, 8]
E_ON = 0.02                       # Part AL's saturated-feature threshold on a basis-free singular value
E_SECANT = 0.2                    # Part AL rule ii: the secant at the first checkpoint with e_tot at or above this
E_SECANT_LOW = 0.1                # the fallback secant (the mean mode alone saturates near 0.13 on the hidden-larger shape)

# the ladder: the thread's ratio-4 pair both ways at N = sqrt(N_v N_h) 1000, 2000, 4000
SHAPES = {"n1000_a": ("planted500", 2000), "n1000_b": ("planted2000", 500),
          "n2000_a": ("planted1000", 4000), "n2000_b": ("planted4000", 1000),
          "n4000_a": ("planted2000", 8000), "n4000_b": ("planted8000", 2000)}
NEW_DATASETS = {f"planted{n}": dict(kind="planted", n_v=n, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0) for n in (4000, 8000)}
SEEDS = {"n1000": [0, 1, 2], "n2000": [0, 1, 2], "n4000": [0]}
CONTROL_SEEDS = {"n1000": [0], "n2000": [0], "n4000": []}       # the matched probit RBM beside the circuit
ARMS = ("paper", "rbm_t")
PILOT_SHAPES = []                 # no pilots (the bench: a pilot costs a row; the dense window is set from the landed N 1000 peaks, PEAK_STEP_REF, and checked per row)
PILOT_STEPS = 2500
PILOT_EVERY = 10
# the static scans (Part 2): the ratio-4 pair at N 400, 1000, 2000, the grid across the dip at 0.005
STATIC_SHAPES = {400: [(800, 200), (200, 800)], 1000: [(2000, 500), (500, 2000)], 2000: [(4000, 1000), (1000, 4000)]}
STATIC_SEEDS = {400: [0, 1], 1000: [0, 1], 2000: [0]}
STATIC_W = [0.0, 0.90, 0.94, 0.96, 0.98] + [round(1.0 + 0.005 * i, 3) for i in range(41)] + [1.22, 1.24, 1.26, 1.28, 1.30]
# the landed reference numbers at N 1000 (results/e4_rkm_noneq, the paper rows at (500, 2000) and (2000, 500), chi every 20, 3000 updates):
# the first chi peak at step 1160 / 940 on seed 0, used to scale the dense window before the pilots land and to the larger sizes
PEAK_STEP_REF = {"n1000_a": 1160, "n1000_b": 940}
_ORIG = {}


def family_of(shape):
    return shape.split("_")[0]


def install():
    """The detector driver's machinery (and the dissipation, non-equilibrium, disorder, Bachtis and collapse scouts' under it) moved to this task's
    root, the two new planted sets registered."""
    if _ORIG:
        return
    Det.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, D_ROOT=D.ROOT, Det_ROOT=Det.ROOT, DATASETS=dict(C.DATASETS))
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; D.ROOT = ROOT; Det.ROOT = ROOT
    C.DATASETS.update(NEW_DATASETS)


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]; D.ROOT = _ORIG["D_ROOT"]; Det.ROOT = _ORIG["Det_ROOT"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()
    Det.restore()


def shape_of(name):
    return SHAPES[name]


def get_rates():
    """The thread's rates: 0.1 x the collapse scout's sized circuit rate on both arms (the matched RBM runs at the circuit's rate, as in Part T), every set."""
    return {name: {arm: B.RATE_FACTOR * C.SCOUT_RATES["paper"] for arm in ARMS} for name in C.DATASETS}


# ---------------------------------------------------------------------------------------------------------------------
# the schedule: a pilot per N 1000 shape, scaled by N^-1/2 to the larger sizes
# ---------------------------------------------------------------------------------------------------------------------
def schedule_path():
    return ROOT / "pilots" / "schedule.json"


def schedule_from_peak(peak_step, window_end=None, rise_updates=None):
    """The dense cadence and the budget from the first local chi peak's step: chi every 20 before 0.7x the peak, every 5 from 0.7x to 1.2x the
    peak (every 2 when the rise, half-rise to peak, spans under 100 updates; Part AM rule iii), every 20 after; the budget 2.5x the peak (at least
    1.25x the window's end), rounded up to 100: the mean mode saturates by about 1.3x the peak on the landed N 1000 rows and the per-flip law
    needs the saturated state."""
    peak = int(peak_step)
    lo = int(max(20, round(0.7 * peak / 10.0) * 10)); hi = int(round(1.2 * peak / 10.0) * 10)
    dense = 2 if (rise_updates is not None and rise_updates < 100) else 5
    budget = int(math.ceil(max(2.5 * peak, 1.25 * (window_end or peak)) / 100.0) * 100)
    hi = min(hi, budget)
    return dict(chi_schedule=[(lo, 20), (hi, dense), (budget, 20)], budget=budget, dense_lo=lo, dense_hi=hi, dense_every=dense, peak_step=peak, window_end=window_end)


def scaled_schedule(shape, pilots):
    """The schedule of a shape: from its own pilot when landed, else from the N 1000 pilot of the same direction (a or b) with every step scaled by
    sqrt(1000 / N) (the first transition's step at the fixed rate scales as N^-1/2, Part P), else from the landed N 1000 reference peak."""
    fam = family_of(shape); direction = shape.split("_")[1]; N = {"n1000": 1000, "n2000": 2000, "n4000": 4000}[fam]
    scale = math.sqrt(1000.0 / N)
    src = pilots.get(shape) or pilots.get(f"n1000_{direction}")
    if src and src.get("peak_first"):
        pf = src["peak_first"]; peak = pf["step_at_peak"] * (scale if src["shape"] != shape else 1.0)
        end = (pf.get("window_end_step") or pf["step_at_peak"]) * (scale if src["shape"] != shape else 1.0)
        rise = (pf.get("rise_updates") or 1000) * (scale if src["shape"] != shape else 1.0)
        out = schedule_from_peak(peak, end, rise); out["source"] = src["id"]; out["scale"] = scale if src["shape"] != shape else 1.0
    else:
        out = schedule_from_peak(PEAK_STEP_REF[f"n1000_{direction}"] * scale); out["source"] = "PEAK_STEP_REF (results/e4_rkm_noneq seed 0) scaled"; out["scale"] = scale
    return out


def run_setting(dataset, nh, shape, arm="paper"):
    S = dict(B.SETTING); S["sizes"] = {ds: [n] for ds, n in SHAPES.values()}
    sch = (jload(schedule_path()) if schedule_path().exists() else {}).get(shape)
    if sch is None:
        sch = scaled_schedule(shape, load_pilots())
    S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]; S["steps"] = S["steps_mnist"] = int(sch["budget"]); S["chi_every"] = 10 ** 9
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, nh, dataset, S)
    S["fdr_every"] = 10 ** 9; S["eps0"] = NQ.EPS0
    S["schedule_source"] = sch.get("source", "schedule.json")
    return S


def load_pilots():
    out = {}
    for p in sorted((ROOT / "pilots").glob("pilot_*.json")):
        r = jload(p); out[r["shape"]] = r
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the run: the detector row (Part AH) with the chain means (the ordered energies, the exact frozen fraction, the basis-free count)
# ---------------------------------------------------------------------------------------------------------------------
def cross_cov_svals(vc, hc, n_v, n_h, k_top=6):
    """The singular values of the chains' cross-covariance <vc hc^T>_c / sqrt(N_v N_h) (Part AL's basis-free ordered energies) through the thin QR
    of the (B, N) mean matrices (the cross-covariance has rank at most B), and the eigenvalues of <vc vc^T>_c / N_v."""
    Bn = vc.shape[0]
    Qa, Ra = np.linalg.qr(vc.T, mode="reduced"); Qb, Rb = np.linalg.qr(hc.T, mode="reduced")     # vc^T hc = Q_a (R_a R_b^T) Q_b^T
    core = Ra @ Rb.T / (Bn * math.sqrt(n_v * n_h))
    sv = np.linalg.svd(core, compute_uv=False)
    ev = (np.linalg.svd(vc / math.sqrt(Bn * n_v), compute_uv=False) ** 2)
    return sv[:k_top], ev[:k_top], int((sv > E_ON).sum()), int((ev > E_ON).sum())


class Run(Det.DetRun):
    """The dissipation scout's row with the detector readings (no bank energy: the curve is not loaded) and the chains' per-node time means at every
    chi checkpoint; the matched probit RBM arm `rbm_t` runs the disorder scout's update."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None):
        super().__init__(dataset, arm, nh, seed, device, setting, rates, steps=steps, tag=tag, every=every, curve=None)
        self.config["dissip_size"] = dict(task="clln-e4-rkm-dissip-size", schedule_source=setting.get("schedule_source"), e_on=E_ON,
                                          recording="per chi checkpoint: Part V's columns, Part AH's det_* readings (q, q_h, q_v, u, flips; no bank), chi_within, the fluctuation heats "
                                                    "fluct_v / fluct_h and the bulk variances var_av / var_ah (det_chain fields), the sign-aware ordered energy e_u<k> of every tracked "
                                                    "singular pair from the chains' time means, their sum e_tot, the exact frozen fractions q_v_exact, q_h_exact, f_exact, the "
                                                    "basis-free singular values cvh_sv<k> with the count n_modes_cvh and the visible eigenvalues cvv_ev<k> with n_modes_cvv")
        jdump(self.config, self.dir / "config.json")

    def shape_name(self):
        for k, v in SHAPES.items():
            if v == (self.dataset, self.nh):
                return k
        raise KeyError((self.dataset, self.nh))

    def update(self):
        if self.arm == "rbm_t":
            return NQ.Run.update(self)
        return super().update()

    def chi_and_tau(self, U, k, V=None):
        m = self.model; S = self.setting; Bn = S["chi_chains"]; n = S["chi_sweeps"]
        ch = self.chain()
        seed = 777 + self.seed
        gen = torch.Generator().manual_seed(seed)
        idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
        v0 = (self.X[idx].double() / self.half)
        Uk = torch.tensor(U[:, :k], dtype=torch.float64); Vk = torch.tensor(V[:, :k], dtype=torch.float64)
        W = ch.W; gh = ch.gain_h(); gv = ch.gain_v()
        f_h = (self.u_pl @ W) * gh
        v_img = f_h / max(float(f_h.norm()), 1e-300)
        f_v = (W @ v_img) * gv
        dirs_v = torch.cat([Uk, self.u_pl[:, None]], 1); dirs_h = torch.cat([Vk, v_img[:, None]], 1)
        burn = n // 4
        rec, det = Det.det_chain(ch, v0, n, gen, dirs_v=dirs_v, dirs_h=dirs_h, burn=burn, curve=None, sigma_t=self.sigma_t, fields=True, chain_means_from=burn, hist=False)
        out = self._moments(rec.mv[:, :, :k] / self.n_v, burn, k, self.n_v)
        out["hidden"] = self._moments(rec.mh[:, :, :k] / self.nh, burn, k, self.nh)
        out["cross"] = self._cross(rec.mv[:, :, :k] / self.n_v, rec.mh[:, :, :k] / self.nh, burn, k, self.n_v, self.nh)
        ent = Q.entropy_summary(rec, burn, self.n_v + self.nh)
        extra = {f"sig_{kk}": vv for kk, vv in ent.items()}
        flips = Q.flips_per_sweep(ent, self.n_v, self.nh)
        extra.update(flips_per_sweep=flips, sig_per_flip=ent["sigma_cv"] / flips if flips > 0 else float("nan"),
                     sig_lin_per_flip=ent["sigma_lin_cv"] / flips if flips > 0 else float("nan"), heat_per_flip=ent["dE_h"] / flips if flips > 0 else float("nan"))
        mp = rec.mv[burn:, :, k] / math.sqrt(self.n_v); mh_ = rec.mh[burn:, :, k] / math.sqrt(self.nh)
        extra.update(m_pl=float(np.abs(mp.mean(0)).mean()), m_pl_rms=float(np.sqrt((mp ** 2).mean())), chi_pl=float((rec.mv[burn:, :, k]).var()),
                     m_pl_h=float(np.abs(mh_.mean(0)).mean()), m_pl_h_rms=float(np.sqrt((mh_ ** 2).mean())))
        u1 = Uk[:, 0]
        extra.update(overlap_u1_pl=float(abs(u1 @ self.u_pl)), overlap_v1_img=float(abs(Vk[:, 0] @ v_img)))
        extra.update(cos_round=float(f_v @ self.u_pl / max(float(f_v.norm()), 1e-300)),
                     cos_W=float(((W @ (W.T @ self.u_pl)) @ self.u_pl) / max(float((W @ (W.T @ self.u_pl)).norm()), 1e-300)),
                     unif_h=float(f_h.abs().sum() / (math.sqrt(self.nh) * max(float(f_h.norm()), 1e-300))),
                     unif_v=float(f_v.abs().sum() / (math.sqrt(self.n_v) * max(float(f_v.norm()), 1e-300))),
                     field_h_rms_arg=float(f_h.norm() / math.sqrt(self.nh)), field_v_rms_arg=float(f_v.norm() / math.sqrt(self.n_v)))
        extra.update(gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()), gain_h_cv=float(gh.std() / gh.mean()) if gh.numel() > 1 else 0.0,
                     gain_v_cv=float(gv.std() / gv.mean()) if gv.numel() > 1 else 0.0,
                     beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()))
        if isinstance(ch, Q.CircuitChain):
            extra.update(M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        extra.update(dw_rms=math.sqrt(self._dw2 / self._dw_n) if self._dw_n else float("nan"), w_disp=float((m.W.detach() - self.W0_t).norm()),
                     w_norm=float(m.W.detach().norm()), a_norm=float(m.a.detach().norm()), b_norm=float(m.b.detach().norm()))
        self._dw2 = 0.0; self._dw_n = 0
        for name, stt in det["stats"].items():
            for kk in ("mean", "var_t", "tau", "se", "rel_sd_sweep", "sweeps_1pct"):
                extra[f"det_{name}_{kk}"] = stt[kk]
        extra["det_identity_err"] = det["identity_err"]; extra["det_identity_err_v"] = det["identity_err_v"]
        extra["chi_within_u1"] = float(rec.mv[burn:, :, 0].var(0).mean()); extra["chi_within_v1"] = float(rec.mh[burn:, :, 0].var(0).mean())
        for kk in ("fluct_h", "fluct_v", "mean_h", "mean_v", "fluct_h_se", "fluct_v_se", "var_ah", "var_av"):
            extra[f"det_{kk}"] = det["fields"][kk]
        # the chains' time means: the sign-aware ordered energy of every tracked pair, the exact frozen fractions, the basis-free count
        vc = rec.v_cmean.numpy(); hc = rec.h_cmean.numpy()
        pv = vc @ U[:, :k] / math.sqrt(self.n_v); ph = hc @ V[:, :k] / math.sqrt(self.nh)
        e_k = (pv * ph).mean(0)
        for i in range(k):
            extra[f"e_u{i + 1}"] = float(e_k[i])
        q_v = float((vc ** 2).sum(1).mean() / self.n_v); q_h = float((hc ** 2).sum(1).mean() / self.nh)
        extra.update(e_tot=float(e_k.sum()), q_v_exact=q_v, q_h_exact=q_h, f_exact=(self.n_v * q_v + self.nh * q_h) / (self.n_v + self.nh))
        sv, ev, n_cvh, n_cvv = cross_cov_svals(vc, hc, self.n_v, self.nh)
        for i in range(min(4, sv.size)):
            extra[f"cvh_sv{i + 1}"] = float(sv[i]); extra[f"cvv_ev{i + 1}"] = float(ev[i])
        extra.update(e_tot_cvh=float(sv.sum()), n_modes_cvh=n_cvh, n_modes_cvv=n_cvv)
        self.det_hist.append(dict(n_sweeps=det["n_hist_sweeps"], chains=det["chains"], **{kk: v_ for kk, v_ in det["hist"].items()}))
        self._extra = extra
        return out


def make_run(shape, arm, seed, steps=None, tag="", setting=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, shape, arm)
    return Run(ds, arm, nh, seed, "cpu", S, get_rates(), steps=steps, tag=tag, every=25)


# ---------------------------------------------------------------------------------------------------------------------
# data, bench, declare
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    rep = {}
    for name in sorted({v[0] for v in SHAPES.values()}):
        t0 = time.time(); Dd = C.get_data(name); S = Dd["spins"]; ce = Dd["cov_eig"]
        rep[name] = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), cov_eig_top4=ce[:4].tolist(), cov_eig_median=float(np.median(ce)), seconds=time.time() - t0)
        for other_root in (NONEQ_ROOT, results_dir("e4_rkm_bachtis"), DISS_ROOT):
            other = other_root / "data" / f"{name}.npz"
            if other.exists():
                rep[name][f"equals_{other_root.name}_file"] = bool(np.array_equal(np.load(other)["spins"], S))
        print(name, json.dumps(rep[name]))
    (ROOT / "data").mkdir(parents=True, exist_ok=True)
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape in a.shapes:
        ds, nh = shape_of(shape)
        for arm in a.arms:
            S = run_setting(ds, nh, shape, arm); sch = list(S["chi_schedule"]); budget = S["steps"]; S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
            t = time.time(); r = Run(ds, arm, nh, 0, "cpu", S, get_rates(), steps=100, tag="bench", every=10 ** 9); t_init = time.time() - t
            r.t0 = time.time(); t = time.time()
            for _ in range(a.n_upd):
                r.update()
            t_upd = (time.time() - t) / a.n_upd
            W = r.model.W.detach().cpu().numpy(); t = time.time(); U, Sv, Vt = rkm.svd_np(W); t_svd = time.time() - t; kk = min(K_MODES + 2, len(Sv))
            t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
            t = time.time(); r.operating_points(); t_ops = time.time() - t
            n_chi = sum(((u - (sch[i - 1][0] if i else 0)) // e) for i, (u, e) in enumerate(sch))
            n_sv = budget // 25
            est = (budget * t_upd + n_chi * (t_chi + t_ops + t_svd) + n_sv * t_svd) / 3600
            row = dict(n_v=r.n_v, nh=nh, N=r.N, arm=arm, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_chi_s=t_chi, t_ops_s=t_ops, n_chi=n_chi, budget=budget, chi_schedule=sch, est_row_h=est,
                       load_at_bench=float(open("/proc/loadavg").read().split()[0]), rss_gb=float(open(f"/proc/{os.getpid()}/status").read().split("VmRSS:")[1].split()[0]) / 1e6)
            out[f"{shape}_{arm}"] = row
            print(shape, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            jdump(out, ROOT / "bench.json")
            del r
    plan = {}
    for fam, seeds in SEEDS.items():
        for shape in [s for s in SHAPES if family_of(s) == fam]:
            for arm, ss in (("paper", seeds), ("rbm_t", CONTROL_SEEDS[fam])):
                k = f"{shape}_{arm}"
                ref = out.get(k) or out.get(f"{shape}_paper")
                if ref and ss:
                    plan[k] = ref["est_row_h"] * len(ss)
    out["_plan_lane_hours_part1"] = dict(plan, total=sum(plan.values()))
    jdump(out, ROOT / "bench.json"); print("plan lane-hours (Part 1)", json.dumps(out["_plan_lane_hours_part1"]))


def predictions_for(n_v, n_h, V0_v=None, V0_h=None):
    """The declared bands per shape: k_e at the onset slaving s = (N_v / N_h)^(1/4) from Part X's first-order coefficients with the per-layer bulk
    variances (r_eff; Part X rule i), k_e saturated, k_f 1; the bands are the predictions with their tolerances."""
    s = T.slaving_s(n_v, n_h)
    c = T.coefficients(n_v, n_h)
    if V0_v is not None and V0_h is not None:
        r = T.r_eff(n_v, n_h, V0_v, V0_h); a_v = (2 + V0_v) / (2 * (1 + V0_v)); a_h = (2 + V0_h) / (2 * (1 + V0_h)); b = T.BETA_SAT
        cv = (b * r - a_h) / (r - 1); ch = (a_v * r - b) / (r - 1)
        k_e_meas = (cv + ch * s * s) / s
    else:
        r = cv = ch = k_e_meas = None
    return dict(s=s, k_e_onset_bare=c["k_e_onset"], k_e_saturated_bare=c["k_e_saturated"], alpha=c["alpha"], r_eff=r, c_v=cv, c_h=ch, k_e_onset_measured_V0=k_e_meas, V0_v=V0_v, V0_h=V0_h)


def cmd_declare(a):
    bench = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    preds = {}
    for shape, (ds, nh) in SHAPES.items():
        n_v = C.DATASETS[ds]["n_v"]
        preds[shape] = predictions_for(n_v, nh)
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-dissip-size",
        base="the dissipation scout's declaration results/e4_rkm_dissipation/declared.json (Part V) and the detector scout's results/e4_rkm_detector/declared.json (Part AH), and under them the non-equilibrium, disorder, off-diagonal and Bachtis scouts' for every clause not restated here: the machine (paper = the binarized circuit at beta 0.1, leak 1e-4 S, sigma0 1e-3 S; rbm_t = the matched probit RBM with the circuit's per-layer gains frozen at their init mean, Part T), the 0.1x sized rates (1.275e-6 on both arms), PCD-1 with minibatch 64, the planted generator (c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0; planted4000 and planted8000 new, the same generator), the chi chains (128 persistent chains, 300 sweeps, burn 75), the first-transition estimator (first_window / peak_first / first_local_peak), the entropy-production estimator (the control-variate form), the flip count, det_chain's readings (q_v, q_h, the flips, the fluctuation heats and bulk variances from the field accumulators)",
        question="do the heat law's kink location, after-slope and per-flip coefficients of Parts V and X, measured on training rows at N 200 to 500 only, hold at N 1000, 2000 and 4000 with three seeds per shape at N 2000, and what is the true size exponent of the static critical rounding (Part AH's 6.7 N^(-0.74) read on a 0.02 grid, an upper bound by Part AH's own reading) on a 0.005 grid (coordinator's adversarial review of the dissipation thread, 2026-10-29, item 3)",
        shapes={k: dict(dataset=v[0], n_v=C.DATASETS[v[0]]["n_v"], nh=v[1], N=math.sqrt(C.DATASETS[v[0]]["n_v"] * v[1]), ratio=v[1] / C.DATASETS[v[0]]["n_v"]) for k, v in SHAPES.items()},
        seeds=SEEDS, control_seeds=CONTROL_SEEDS, arms=list(ARMS),
        protocol=dict(
            cadence="Part P's protocol at the thread's 0.1x rates with the chi series dense through the first transition: chi every 20 updates before 0.7x the first local chi peak's step, every 5 from 0.7x to 1.2x the peak (every 2 when the rise from the half-rise to the peak spans under 100 updates, Part AM rule iii), every 20 after; the budget 2.5x the peak's step, at least 1.25x the first window's end, rounded up to 100 (the mean mode's ordered energy saturates by about 1.3x the peak on the landed N 1000 rows of results/e4_rkm_noneq; the per-flip law's secant needs e_tot 0.2 and the whole-row fit the saturated state)",
            pilots="no pilots (the bench, results/e4_rkm_dissip_size/bench.json: a chi checkpoint costs 22 s at N 1000 and 65 s at N 2000 on this machine at a load of 22, so a cadence-10 pilot costs a row); the dense window is set from the landed N 1000 rows' first chi peak at the same configuration and seed 0 (results/e4_rkm_noneq, planted500_paper_nh2000_s0 peak at step 1160 and planted2000_paper_nh500_s0 at 940, cadence 20, 3000 updates), the N 2000 and N 4000 peaks scaled by sqrt(1000 / N) (the first transition's step at the fixed rate scales as N^-1/2, Part P), the dense window 0.7x to 1.2x the predicted peak; every row's realized first local chi peak and kink are checked inside its dense window at the analysis (`peak_inside_dense`, `kink_inside_dense`), and a row that misses is re-run with an amended window",
            recording="per chi checkpoint: Part V's columns (sigma per spin with its halves and linearized part, the flips, |m| along u1..u6 and the planted mode, the alignment, uniformity and step columns), Part AH's det_* readings (q, q_h, q_v, u, flips with their per-sweep noise; no bank energy), chi_within per layer, the fluctuation heats fluct_v / fluct_h and the bulk variances var_av / var_ah, and from the chains' per-node time means over the post-burn sweeps the sign-aware ordered energy e_u<k> of the six tracked singular pairs (Part AL), e_tot = their sum, the exact frozen fractions q_v_exact, q_h_exact and f_exact = (N_v q_v + N_h q_h) / (N_v + N_h) (Part AF rule ii), the basis-free singular values of the cross-covariance cvh_sv1..4 with the count above 0.02 (Part AL rule i, Part AP) and the visible eigenvalues",
            readings="per row: (i) the kink: the two-segment fit of sigma per spin against w_eff along u1 over the dissipation scout's window (from the Bachtis window's first point to 1.5x past the first local chi peak; NQ.two_segment_fit), the breakpoint minus the first local chi peak's w_eff (Part S rule v) and minus the onset 1.0, the slopes before and after in sigma_init per unit w_eff, the slope factor with Part AH rule ii's clause (a kink: after over before at least 3, the same sign); the same fit on sigma_lin, on q_v and q_h (the layers' signed flip-weighted inputs), on the flips and on sigma per flip; every fit on the dense series and on its cadence-20 subsample (the landed rows' cadence; the dense series weights the rounding near the kink more); (ii) k_e: the secant from the init to the first checkpoint with e_tot at or above 0.2 on sigma_lin / sigma_lin(0) (Part AL rule ii; the secant at 0.1 beside it, the mean mode alone saturating near 0.13 on the hidden-larger shape), and the whole-row least squares of sigma_lin / sigma_lin(0) = 1 - k x on x = e_tot (the sum of the six pairs' sign-aware energies) with its rms residual; (iii) k_f: the whole-row least squares of flips / flips(0) = 1 - k_f f_exact and the secant at the e_tot 0.2 checkpoint; (iv) the first local chi peak's w_eff and step, sigma at the peak over its init, the rise's update span and the number of chi points in it",
            part2="static planted-coupling scans as Part AH's `static` command runs them (rkm_noneq.planted_instance's W family through the detector's ARPACK secant builder, the circuit chain, 128 chains x 300 sweeps, burn 75, random +-1 starts, the field accumulators) at (800, 200), (200, 800) [N 400, seeds 0 and 1], (2000, 500), (500, 2000) [N 1000, seeds 0 and 1], (4000, 1000), (1000, 4000) [N 2000, seed 0], every target checked above the realization's bulk edge (the circuit w_eff of the random matrix at c 0; Part AO rule iii: a target at or below it raises), the grid: the init, 0.90, 0.94, 0.96, 0.98, then 1.000 to 1.200 in 0.005 (41 points), then 1.22 to 1.30 in 0.02 (51 points per file). Readings per file (Part AH's part3_file_summary): Q = Phi_v - Phi_h over Q_0 against w_eff, the first-order and full mean-field forms on the measured magnetizations with the per-layer V0 from the init, the dip below each form (depth, position, the half width at half depth on the grid and by linear interpolation of the crossings, Part AA rule i), the per-layer rises, the critical point (the maximum of chi_within on the visible layer), the before-slope; the exponents of the depth and the half width against N over N 400, 1000, 2000 with the fit's standard errors, and the same fits with Part AH's 0.02-grid points at N 400 and 2000 beside (the same shapes, the same W family, seeds 0 and 1)"),
        predictions=dict(
            P1_kink_location=dict(statement="the kink sits below the first local chi peak by 0.03 to 0.08 of w_eff and above the onset w_eff 1 on every row at every size (Part V: 0.05 to 0.07 below the peak at N 200 to 500; the peak's own finite-size shift above the onset shrinks as N^(-0.11) on Part AH's static scans, so the distance to the peak is expected to shrink slowly, about 0.06 at N 1000 to 0.045 at N 4000, and the kink minus onset to stay in 0.0 to 0.11)",
                                  band_kink_minus_peak=[-0.08, -0.03], band_kink_minus_onset=[0.0, 0.11], tolerance_size_trend="the shape means of |kink - peak| non-increasing with N within 0.015"),
            P2_after_slope=dict(statement="the after-slope of sigma per spin against w_eff is -1.6 to -2.1 of sigma_init per unit w_eff at every size (size-free: the mean-field growth of m_v m_h above the onset); the before-slope is the finite-size rounding and shrinks with the SMALLER layer's size (Part V: -0.16 at 100 spins, -0.07 at 250 to 283): expected -0.05 or less in magnitude at N 1000 (500 spins), -0.035 at N 2000, -0.025 at N 4000 on the cadence-20 subsample (within a factor 1.5), so the slope factor grows from about 25 at N 500 to 40 at N 1000 and 80 at N 4000",
                                band_after_slope=[-2.3, -1.5], band_before_slope_magnitude_max={"n1000": 0.075, "n2000": 0.055, "n4000": 0.04}, slope_factor_min={"n1000": 20, "n2000": 30, "n4000": 40}),
            P3_k_e=dict(statement="the heat law's coefficient on the ordered energy is Part X's alpha (s + 1 / s) at the onset slaving s = (N_v / N_h)^(1/4), 1.98 bare at ratio 4 both ways (alpha 0.93), re-read per shape with the measured per-layer bulk variances (Part X rule i; the per-layer form changes it by under 0.1), size-free; the secant at e_tot 0.2 within 0.3 of it, the whole-row least squares on e_tot within the uniform band 1.7 to 2.3 (Part V's 1.8 to 2.2 across ratios 1/16 to 16), no trend with N beyond 0.2 on the shape means",
                        band_secant=[1.68, 2.28], band_whole_row=[1.7, 2.3], per_shape={k: dict(k_e_onset_bare=v["k_e_onset_bare"], k_e_saturated_bare=v["k_e_saturated_bare"], s=v["s"]) for k, v in preds.items()}),
            P4_k_f=dict(statement="the flips law's coefficient on the exact spin-weighted frozen fraction is 1.0 (Part AF rule ii: 0.97 to 1.05 on every shape and machine), size-free", band=[0.9, 1.1]),
            P5_control=dict(statement="the matched probit RBM (rbm_t) on the same seed shows the same kink location within 0.02 of w_eff, the same after-slope within 0.3, k_e within 0.3 and k_f within 0.1 (Part T: the per-layer temperature rule is the whole measured difference at the first transition; Part AF: the flips law holds on both machines)",
                            tolerances=dict(kink=0.02, after_slope=0.3, k_e=0.3, k_f=0.1)),
            P6_static_dip=dict(statement="on the 0.005 grid the dip's depth at N 400 reads at least the 0.02 grid's 0.080 to 0.083 of Q_0 and at N 2000 within 15 percent of the 0.01 grid's 0.023 to 0.024 (that grid resolved it), so the depth exponent over N 400 to 2000 falls below the 0.02 grid's 0.74 (Part AH's own reading: the grid-resolved pairs gave 0.66): expected 0.60 to 0.72 with a standard error under 0.08; the half width's exponent 0.40 to 0.60 on both directions (the finite-size rounding width of the slow mode, Part AA's N^(-0.5), against Part AH's grid-limited 0.34 and 0.53); the per-layer rise's exponent 0.7 to 0.9 (Part AH's 0.80); the critical point's distance to the onset N^(-0.05 to -0.2)",
                              band_depth_exponent=[0.60, 0.72], band_width_exponent=[0.40, 0.60], band_rise_exponent=[0.70, 0.90], depth_N400_min=0.080, depth_N2000_band=[0.0195, 0.0275]),
            P7_sizes="the N 4000 rows (one seed each) read inside P1 to P4's bands; if their rows cannot finish inside about 30 lane-hours in total they are declared a stretch and the ladder is reported to N 2000 (the brief's rule)"),
        compute=dict(lanes="CPU only, single-thread torch on logical cores 7 and 8 (taskset, OMP and MKL threads 1, CUDA hidden), no GPU; the pace rules suspended by the RKM priority; one JSON record per row in rows/ at the analysis, one static file per (shape, seed)",
                     order=["bench", "the N 1000 pilots (both shapes)", "the N 1000 paper rows (3 seeds x 2 shapes) and the rbm_t rows (seed 0 x 2)", "the static scans at N 400 and N 1000", "the N 2000 paper rows (3 seeds x 2) and the rbm_t rows (seed 0 x 2)", "the static scans at N 2000", "the N 4000 paper rows (seed 0 x 2)", "analysis, figures, report"],
                     cut_order=["the N 4000 rows (declared a stretch)", "the N 2000 rbm_t rows", "the N 1000 static second realization"], bench=bench.get("_plan_lane_hours_part1")),
        static=dict(shapes={str(N): v for N, v in STATIC_SHAPES.items()}, seeds={str(N): v for N, v in STATIC_SEEDS.items()}, w_targets=STATIC_W, reference="results/e4_rkm_detector/static/static_<nv>_<nh>_s<seed>.json (the 0.02 grid; 0.01 across the dip at N >= 1600)"),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# pilot, schedule, rows, static, queue, lane
# ---------------------------------------------------------------------------------------------------------------------
def pilot_record(r, steps):
    """The pilot's departures, the first-transition peak (the Bachtis estimator, the window's end), the first LOCAL chi peak (Part S rule v), the
    rise's update span (half-rise to peak) and the step where the ordered energy reaches 0.9 of its end value."""
    dep = base.pilot_departures(r)
    M = {k: np.array([m.get(k, np.nan) for m in r.metrics]) for k in r.metrics[-1]}
    cfg = dict(n_v=r.n_v, nh=r.nh)
    depd = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in depd.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    out = dict(departures=dep, weff_u1_end=float(M["weff_u1"][-1]), sv1_end=float(M["sv1"][-1]), seconds=float(M["t"][-1]), n_chi_points=int(np.isfinite(M["chi_u1"]).sum()))
    if pf:
        y = cur["u1"]["chi_first"]; fin = np.where(np.isfinite(y))[0]; st = cur["u1"]["step"]
        pf["window_end_step"] = int(st[fin[-1]]) if fin.size else None; pf["window_start_step"] = int(st[fin[0]]) if fin.size else None
        chi = cur["u1"]["chi"]; w = cur["u1"]["w"]; inside = np.isfinite(y)
        ifp = NQ.first_local_peak(st, w, chi, inside)
        if ifp is not None:
            pf["step_at_local_peak"] = int(st[ifp]); pf["w_at_local_peak"] = float(w[ifp]); pf["chi_local_peak"] = float(chi[ifp])
            base_ = float(np.nanmedian(chi[:5])); half = 0.5 * (base_ + chi[ifp]); j = np.where((chi > half) & (np.arange(chi.size) <= ifp))[0]
            pf["rise_updates"] = int(st[ifp] - st[j[0]]) if j.size else None
            pf["step_at_peak"] = int(st[ifp])          # the schedule follows the first LOCAL peak (the Bachtis argmax can sit on a later rise)
        else:
            pf["rise_updates"] = None
    out["peak_first"] = pf
    fin = np.isfinite(M["e_tot"]); e = M["e_tot"][fin]; st = M["step"][fin]
    if e.size > 10:
        e_end = float(np.mean(e[-max(3, e.size // 10):])); j = np.where(e >= 0.9 * e_end)[0]
        out["e_tot_end"] = e_end; out["e_sat_step"] = int(st[j[0]]) if j.size else None
        j2 = np.where(e >= E_SECANT)[0]; out["e_02_step"] = int(st[j2[0]]) if j2.size else None
    return out


def cmd_pilot(a):
    ds, nh = shape_of(a.shape)
    S = run_setting(ds, nh, a.shape, "paper"); S["chi_schedule"] = [(a.steps, PILOT_EVERY)]; S["steps"] = S["steps_mnist"] = a.steps; S["schedule_source"] = "pilot"
    r = Run(ds, "paper", nh, a.seed, "cpu", S, get_rates(), steps=a.steps, tag="pilot", every=PILOT_EVERY)
    r.train()
    rec = dict(shape=a.shape, id=r.id, dataset=ds, arm="paper", nh=nh, n_v=r.n_v, N=r.N, steps=a.steps, rate=r.rate, chi_every=PILOT_EVERY, **pilot_record(r, a.steps))
    if rec["peak_first"]:
        rec["implied"] = schedule_from_peak(rec["peak_first"]["step_at_peak"], rec["peak_first"].get("window_end_step"), rec["peak_first"].get("rise_updates"))
    (ROOT / "pilots").mkdir(parents=True, exist_ok=True)
    p = ROOT / "pilots" / f"pilot_{a.shape}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    """Every shape's schedule into pilots/schedule.json (idempotent): from its own pilot when landed, else scaled from the N 1000 pilot of the same direction."""
    pilots = load_pilots(); out = {}
    for shape in SHAPES:
        out[shape] = scaled_schedule(shape, pilots); print(shape, json.dumps(out[shape]))
    (ROOT / "pilots").mkdir(parents=True, exist_ok=True)
    jdump(out, schedule_path())


def wait_for_pilot(shape, max_wait_s=4 * 3600):
    """A row of an N 1000 shape waits for its pilot's record (the schedule); the larger sizes wait for the N 1000 pilot of their direction; no wait
    when the plan runs no pilots (PILOT_SHAPES empty: the schedule comes from the landed reference peaks)."""
    direction = shape.split("_")[1]; src = ROOT / "pilots" / f"pilot_n1000_{direction}.json"
    if not PILOT_SHAPES:
        return src.exists()
    t0 = time.time()
    while not src.exists():
        if time.time() - t0 > max_wait_s:
            print(f"no pilot record {src} after {max_wait_s} s: using the scaled reference peak", flush=True); return False
        time.sleep(60)
    return True


def cmd_run(a):
    if not a.no_wait:
        wait_for_pilot(a.shape)
    cmd_schedule(argparse.Namespace())
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def bulk_edge_circuit(n_v, n_h, seed):
    """The realization's bulk edge: the circuit's w_eff along the top left singular vector of the random matrix (c 0) of the detector's W family."""
    inst = Det.planted_fast(n_v, n_h, None, seed)
    return float(inst["weff"]["circuit"])


def run_static_file(nv, nh, seed, ws, chains=128, sweeps=300, burn=75):
    """One JSON per (shape, seed) with every point of the scan, resumable point by point; every planted target checked above the realization's bulk
    edge before the first point (Part AO rule iii)."""
    p = ROOT / "static" / f"static_{nv}_{nh}_s{seed}.json"; p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(".partial.json")
    rows = jload(part)["rows"] if part.exists() else []
    done = {round(r["w_target"], 4) for r in rows}
    edge = bulk_edge_circuit(nv, nh, seed)
    bad = [w for w in ws if w != 0.0 and not (w > edge)]
    if bad:
        raise ValueError(f"static ({nv}, {nh}) seed {seed}: the targets {bad} are at or below the realization's bulk edge {edge:.4f} (a target there is a bulk direction, not a planted mode)")
    print(f"static ({nv},{nh}) s{seed}: bulk edge {edge:.4f}, {len(ws)} targets, {len(done)} done", flush=True)
    t0 = time.time()
    for w in ws:
        if round(w, 4) in done:
            continue
        r = Det.static_point(nv, nh, w, seed, curve=None, chains=chains, sweeps=sweeps, burn=burn)
        r["bulk_edge"] = edge
        rows.append(r)
        print(f"static ({nv},{nh}) s{seed} w {w:.3f} weff {r['weff']:.4f} m_v {r['m_v']:.3f} m_h {r['m_h']:.3f} sigma_lin {r['sigma_lin']:.4g} fluct_v {r['fluct_v']:.4g} fluct_h {r['fluct_h']:.4g} "
              f"chiw_v {r['chi_within_v']:.3f} chiw_h {r['chi_within_h']:.3f} flips {r['flips']:.1f} {r['seconds']:.0f}s", flush=True)
        jdump(dict(n_v=nv, n_h=nh, seed=seed, kind="static", bulk_edge=edge, rows=rows, written=utcnow()), part)
    jdump(dict(n_v=nv, n_h=nh, seed=seed, kind="static", bulk_edge=edge, w_targets=list(ws), chains=chains, sweeps=sweeps, burn=burn, rows=rows, seconds=time.time() - t0, written=utcnow()), p)
    part.unlink(missing_ok=True)
    return p


def cmd_static(a):
    for s in a.shapes:
        nv, nh = (int(x) for x in s.split("_"))
        for seed in a.seeds:
            run_static_file(nv, nh, seed, a.weff or STATIC_W, chains=a.chains, sweeps=a.sweeps, burn=a.burn)


def job_list():
    """The jobs in the declared order: the N 1000 pilots, the N 1000 rows, the N 400 and N 1000 statics, the N 2000 rows, the N 2000 statics, the N 4000 rows."""
    jobs = []
    for shape in PILOT_SHAPES:
        jobs.append(dict(id=f"pilot_{shape}", kind="pilot", shape=shape))
    def rows_of(fam):
        out = []
        for seed in SEEDS[fam]:
            for shape in [s for s in SHAPES if family_of(s) == fam]:
                out.append(dict(id=f"row_{shape}_paper_s{seed}", kind="row", shape=shape, arm="paper", seed=seed))
        for seed in CONTROL_SEEDS[fam]:
            for shape in [s for s in SHAPES if family_of(s) == fam]:
                out.append(dict(id=f"row_{shape}_rbm_t_s{seed}", kind="row", shape=shape, arm="rbm_t", seed=seed))
        return out
    def statics_of(N):
        return [dict(id=f"static_{nv}_{nh}_s{seed}", kind="static", nv=nv, nh=nh, seed=seed) for seed in STATIC_SEEDS[N] for (nv, nh) in STATIC_SHAPES[N]]
    jobs += rows_of("n1000") + statics_of(400) + statics_of(1000) + rows_of("n2000") + statics_of(2000) + rows_of("n4000")
    return jobs


def job_done(j):
    if j["kind"] == "pilot":
        return (ROOT / "pilots" / f"pilot_{j['shape']}.json").exists()
    if j["kind"] == "row":
        ds, nh = shape_of(j["shape"]); d = ROOT / "runs" / C.run_id(ds, j["arm"], nh, j["seed"])
        return (d / "log.txt").exists() and "done" in open(d / "log.txt").read()
    return (ROOT / "static" / f"static_{j['nv']}_{j['nh']}_s{j['seed']}.json").exists()


def cmd_queue(a):
    jobs = job_list(); (ROOT / "queue").mkdir(parents=True, exist_ok=True)
    jdump(dict(written=utcnow(), jobs=jobs), ROOT / "queue" / "jobs.json")
    for j in jobs:
        print(("done " if job_done(j) else "todo ") + j["id"])


def cmd_lane(a):
    """One lane: claim the next undone job (a mkdir lock per job id), run it, repeat; stops when queue/stop exists or nothing is left. The lane is
    pinned from the shell (taskset); `--skip` leaves the named job prefixes to the other lane or to a later decision."""
    torch.set_num_threads(1)
    claims = ROOT / "queue" / "claims"; claims.mkdir(parents=True, exist_ok=True)
    logp = ROOT / "logs" / f"lane_{a.core}.txt"; logp.parent.mkdir(parents=True, exist_ok=True)
    def say(msg):
        line = f"[{utcnow()}] lane {a.core}: {msg}"; print(line, flush=True)
        with open(logp, "a") as f:
            f.write(line + "\n")
    say(f"start pid {os.getpid()}")
    while True:
        if (ROOT / "queue" / "stop").exists():
            say("stop file seen"); break
        jobs = [j for j in jload(ROOT / "queue" / "jobs.json")["jobs"] if not job_done(j)]
        if a.skip:
            jobs = [j for j in jobs if not any(j["id"].startswith(s) for s in a.skip)]
        picked = None
        for j in jobs:
            try:
                os.mkdir(claims / j["id"]); picked = j; break
            except FileExistsError:
                continue
        if picked is None:
            say("no job left"); break
        t0 = time.time(); say(f"job {picked['id']} start")
        try:
            if picked["kind"] == "pilot":
                cmd_pilot(argparse.Namespace(shape=picked["shape"], steps=PILOT_STEPS, seed=0))
            elif picked["kind"] == "row":
                cmd_run(argparse.Namespace(shape=picked["shape"], arm=picked["arm"], seed=picked["seed"], steps=None, tag="", fresh=False, no_wait=False))
            else:
                run_static_file(picked["nv"], picked["nh"], picked["seed"], STATIC_W)
            say(f"job {picked['id']} done {time.time() - t0:.0f}s")
        except Exception as e:  # pragma: no cover
            say(f"job {picked['id']} FAILED {e!r}")
            (claims / picked["id"]).rename(claims / (picked["id"] + ".failed"))
    say("exit")


# ---------------------------------------------------------------------------------------------------------------------
# analysis: Part 1
# ---------------------------------------------------------------------------------------------------------------------
def finished_rows(root=None, include_pilots=False):
    root = root or ROOT; out = []
    for p in sorted((root / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or (not include_pilots and "pilot" in d.name) or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out.append(d)
    return out


def series_of(d):
    """The per-checkpoint series of a row at its chi checkpoints."""
    M, cfg = C.load_run(d)
    fin = np.isfinite(M["chi_u1"]); n = cfg["n_v"] + cfg["nh"]
    S = dict(step=M["step"][fin], w1=M["weff_u1"][fin], w2=M["weff_u2"][fin], chi1=M["chi_u1"][fin] * cfg["n_v"], chi2=M["chi_u2"][fin] * cfg["n_v"],
             sigma=M["sig_sigma_per_spin"][fin], sigma_se=M["sig_sigma_per_spin_se"][fin], lin=M["sig_sigma_lin_cv"][fin] / n, nl=M["sig_sigma_nl_cv"][fin] / n, dEh=M["sig_dE_h"][fin],
             m1=M["mabs_u1"][fin] * math.sqrt(cfg["n_v"]), m2=M["mabs_u2"][fin] * math.sqrt(cfg["n_v"]), m1h=M["mabsh_u1"][fin] * math.sqrt(cfg["nh"]), m2h=M["mabsh_u2"][fin] * math.sqrt(cfg["nh"]),
             flips=M["sig_flip_h"][fin] * cfg["nh"] + M["sig_flip_v"][fin] * cfg["n_v"])
    S["per_flip"] = S["sigma"] * n / np.where(S["flips"] > 0, S["flips"], np.nan)
    for k in ("e_tot", "e_tot_cvh", "f_exact", "q_v_exact", "q_h_exact", "n_modes_cvh", "cvh_sv1", "cvh_sv2", "cvh_sv3", "e_u1", "e_u2", "e_u3", "m_pl", "m_pl_h", "cos_round",
              "det_q_v_mean", "det_q_h_mean", "det_q_mean", "det_flips_mean", "det_fluct_v", "det_fluct_h", "det_var_av", "det_var_ah", "chi_within_u1", "chi_within_v1", "chi_pl"):
        if k in M:
            S[k] = M[k][fin]
    return S, M, cfg


def kink_fits(S, a0, a1, a2, sub20=False):
    """The two-segment fits over [a0, a2] (a1 the first local chi peak's index) of every reading against w_eff along u1, relative slopes and the
    slope-factor clause; with sub20 the checkpoints at multiples of 20 updates only (the landed rows' cadence)."""
    idx = np.arange(a0, a2 + 1)
    if sub20:
        idx = idx[(S["step"][idx] % 20) == 0]
    x = S["w1"][idx]; w_peak = float(S["w1"][a1]); out = {}
    for name, key in (("sigma", "sigma"), ("lin", "lin"), ("q_v", "det_q_v_mean"), ("q_h", "det_q_h_mean"), ("flips", "flips"), ("per_flip", "per_flip"), ("dEh", "dEh")):
        if key not in S:
            continue
        y = S[key][idx]; ok = np.isfinite(y)
        f = Det.two_segment_fit(x[ok], y[ok]) if ok.sum() >= 8 else None
        if not f:
            out[name] = None; continue
        y0 = float(S[key][0])
        f.update(kink_minus_peak=f["breakpoint"] - w_peak, kink_minus_onset=f["breakpoint"] - 1.0, slope_before_rel=f["slope_before"] / y0 if y0 else None, slope_after_rel=f["slope_after"] / y0 if y0 else None,
                 slope_factor=(f["slope_after"] / f["slope_before"]) if f["slope_before"] else None, y_init=y0, y_peak_over_init=float(S[key][a1] / y0) if y0 else None,
                 is_kink=bool(f["slope_before"] != 0 and np.sign(f["slope_after"]) == np.sign(f["slope_before"]) and abs(f["slope_after"] / f["slope_before"]) >= 3.0),
                 n_points=int(ok.sum()), cadence="20" if sub20 else "dense")
        out[name] = f
    return out


def forms_at(S, i, n_v, n_h):
    """Part X's forms on the row's own magnetizations at checkpoint i (the first two tracked pairs, the per-layer V0 from the init): Q / Q_0 by the full
    form and by the first-order form, and the secant coefficients they predict at the row's e_tot there."""
    V0_v = float(S["det_var_av"][0]); V0_h = float(S["det_var_ah"][0])
    mv = np.array([[S["m1"][i], S["m2"][i]]]); mh = np.array([[S["m1h"][i], S["m2h"][i]]]); e = float(S["e_tot"][i])
    Qf = float(T.heat_formula(mv, mh, n_v, n_h, V0_v, V0_h)[0]); Ql = float(T.heat_linear(mv, mh, n_v, n_h, V0_v=V0_v, V0_h=V0_h)[0])
    return dict(Q_full=Qf, Q_first_order=Ql, k_e_full=(1 - Qf) / e if e > 0 else None, k_e_first_order=(1 - Ql) / e if e > 0 else None, e_pairs12=float(S["m1"][i] * S["m1h"][i] + S["m2"][i] * S["m2h"][i]))


def law_fits(S, n_v=None, n_h=None):
    """k_e: the secant from the init at the first checkpoint with e_tot at or above 0.2 (and 0.1), the whole-row least squares on e_tot (and on the
    basis-free sum), the local slope of the heat against e_tot above the rounding (e_tot 0.1 to 0.3), with Part X's full and first-order forms on the
    row's own magnetizations at the secant points; k_f: the whole-row least squares on f_exact and the secant at the same checkpoint."""
    y = S["lin"] / S["lin"][0]; e = S["e_tot"]; ecv = S["e_tot_cvh"]; fl = S["flips"] / S["flips"][0]; fx = S["f_exact"]
    out = {}
    for name, thr in (("secant_02", E_SECANT), ("secant_01", E_SECANT_LOW)):
        j = np.where(e >= thr)[0]
        if j.size:
            i = int(j[0]); out[name] = dict(step=int(S["step"][i]), e=float(e[i]), w=float(S["w1"][i]), k_e=float((1 - y[i]) / e[i]), k_f=float((1 - fl[i]) / fx[i]) if fx[i] > 0 else None,
                                          e_cvh=float(ecv[i]), k_e_cvh=float((1 - y[i]) / ecv[i]) if ecv[i] > 0 else None, f_exact=float(fx[i]), heat_over_init=float(y[i]), flips_over_init=float(fl[i]))
            if n_v is not None and "det_var_av" in S:
                out[name].update(forms_at(S, i, n_v, n_h))
        else:
            out[name] = None
    sel = (e >= 0.1) & (e <= 0.3) & np.isfinite(y)
    if sel.sum() >= 4:
        c = np.polyfit(e[sel], y[sel], 1); out["local_slope_e01_03"] = dict(k_e=float(-c[0]), intercept=float(c[1]), n=int(sel.sum()))
        cf = np.polyfit(e[sel], fl[sel], 1); out["local_slope_flips_e01_03"] = dict(k=float(-cf[0]), n=int(sel.sum()))
    else:
        out["local_slope_e01_03"] = None; out["local_slope_flips_e01_03"] = None
    def ls(x, yy):
        ok = np.isfinite(x) & np.isfinite(yy)
        A = np.vstack([x[ok], np.ones(ok.sum())]).T; cc, *_ = np.linalg.lstsq(A, yy[ok], rcond=None)
        return dict(k=float(-cc[0]), intercept=float(cc[1]), rms_resid=float(np.sqrt(np.mean((A @ cc - yy[ok]) ** 2))), x_max=float(np.nanmax(x)), n=int(ok.sum()))
    out["k_e_whole_row"] = ls(e, y); out["k_e_whole_row_cvh"] = ls(ecv, y); out["k_e_whole_row_pairs12"] = ls(S["m1"] * S["m1h"] + S["m2"] * S["m2h"], y)
    out["k_f_whole_row"] = ls(fx, fl)
    out["e_tot_end"] = float(e[-1]); out["e_tot_cvh_end"] = float(ecv[-1]); out["f_exact_end"] = float(fx[-1]); out["n_modes_cvh_end"] = int(S["n_modes_cvh"][-1]) if "n_modes_cvh" in S else None
    out["lin_end_over_init"] = float(y[-1]); out["flips_end_over_init"] = float(fl[-1]); out["per_flip_end_over_init"] = float(S["per_flip"][-1] / S["per_flip"][0])
    return out


def row_reading(d):
    """One row's record (the per-row JSON): the first local chi peak, the kink fits (dense and cadence-20), the law fits, the schedule check."""
    S, M, cfg = series_of(d)
    rs = NQ.row_summary(d)
    out = dict(id=d.name, dataset=cfg["dataset"], arm=cfg["arm"], n_v=cfg["n_v"], nh=cfg["nh"], ratio=cfg["nh"] / cfg["n_v"], N=cfg["N"], seed=cfg["seed"], steps=int(S["step"][-1]),
               seconds=float(M["t"][-1]), n_chi=int(S["step"].size), chi_schedule=cfg["setting"]["chi_schedule"], schedule_source=cfg["setting"].get("schedule_source"),
               shape=[k for k, v in SHAPES.items() if v == (cfg["dataset"], cfg["nh"])][0] if any(v == (cfg["dataset"], cfg["nh"]) for v in SHAPES.values()) else None,
               window=rs.get("window"), first_peak=rs.get("first_peak"), bachtis_peak=rs.get("peak_first"), sigma_init=rs["sigma_init"], sigma_end=rs["sigma_end"])
    st = S["step"]
    if rs.get("window") and rs.get("first_peak"):
        a0 = int(np.searchsorted(st, rs["window"][0])); a1 = int(np.searchsorted(st, rs["first_peak"]["step"])); a2 = min(st.size - 1, a1 + max((a1 - a0) // 2, 5))
        out["fit_indices"] = [a0, a1, a2]; out["fit_w_range"] = [float(S["w1"][a0]), float(S["w1"][a1]), float(S["w1"][a2])]
        out["fits_dense"] = kink_fits(S, a0, a1, a2, sub20=False); out["fits_20"] = kink_fits(S, a0, a1, a2, sub20=True)
        # the rise: the chi points between the half-rise and the peak, their cadence
        chi = S["chi1"]; base_ = float(np.nanmedian(chi[:5])); half = 0.5 * (base_ + chi[a1]); j = np.where((chi > half) & (np.arange(chi.size) <= a1))[0]
        if j.size:
            out["rise"] = dict(start_step=int(st[j[0]]), peak_step=int(st[a1]), updates=int(st[a1] - st[j[0]]), n_points=int(a1 - j[0] + 1), cadence=int(np.min(np.diff(st[j[0]: a1 + 1]))) if a1 > j[0] else None)
        dense = [(u, e) for u, e in cfg["setting"]["chi_schedule"] if e <= 5]
        if dense:
            lo = [u for u, e in cfg["setting"]["chi_schedule"]]; i_d = [i for i, (u, e) in enumerate(cfg["setting"]["chi_schedule"]) if e <= 5][0]
            d_lo = cfg["setting"]["chi_schedule"][i_d - 1][0] if i_d > 0 else 0; d_hi = cfg["setting"]["chi_schedule"][i_d][0]
            out["dense_window"] = [d_lo, d_hi]; out["peak_inside_dense"] = bool(d_lo <= st[a1] <= d_hi); out["kink_inside_dense"] = None
            if out["fits_dense"].get("sigma"):
                kw = out["fits_dense"]["sigma"]["breakpoint"]; ks = float(np.interp(kw, S["w1"][: a2 + 1], st[: a2 + 1])); out["kink_step"] = ks; out["kink_inside_dense"] = bool(d_lo <= ks <= d_hi)
    out["law"] = law_fits(S, cfg["n_v"], cfg["nh"])
    init = dict(V0_v=float(S["det_var_av"][0]), V0_h=float(S["det_var_ah"][0]), fluct_v=float(S["det_fluct_v"][0]), fluct_h=float(S["det_fluct_h"][0]), sigma=float(S["sigma"][0]), lin=float(S["lin"][0]))
    out["init"] = init; out["predictions"] = predictions_for(cfg["n_v"], cfg["nh"], init["V0_v"], init["V0_h"])
    out["_series"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in S.items()}
    return out


def gstats(vals):
    return NQ.gstats(vals)


def part1_summary(rows):
    """Per shape and arm: the group statistics of every reading; the control comparison per seed; the clause readings."""
    groups = {}
    for r in rows:
        groups.setdefault(f"{r['shape']}_{r['arm']}", []).append(r)
    summ = {}
    for key, rs in groups.items():
        g = dict(shape=rs[0]["shape"], arm=rs[0]["arm"], n_v=rs[0]["n_v"], nh=rs[0]["nh"], N=rs[0]["N"], n=len(rs), seeds=[r["seed"] for r in rs], seconds=gstats([r["seconds"] for r in rs]))
        for cad in ("fits_dense", "fits_20"):
            for name in ("sigma", "lin", "q_v", "q_h", "flips", "per_flip"):
                F = [r.get(cad, {}).get(name) for r in rs]; F = [f for f in F if f]
                if not F:
                    continue
                g[f"{cad}_{name}"] = dict(kink_w=gstats([f["breakpoint"] for f in F]), kink_minus_peak=gstats([f["kink_minus_peak"] for f in F]), kink_minus_onset=gstats([f["kink_minus_onset"] for f in F]),
                                           slope_before_rel=gstats([f["slope_before_rel"] for f in F]), slope_after_rel=gstats([f["slope_after_rel"] for f in F]), slope_factor=gstats([f["slope_factor"] for f in F]),
                                           z=gstats([f["z_change"] for f in F]), n_kink=int(sum(1 for f in F if f["is_kink"])), peak_over_init=gstats([f["y_peak_over_init"] for f in F]), n_points=gstats([f["n_points"] for f in F]))
        g["chi_peak_w"] = gstats([r["first_peak"]["w"] for r in rs if r.get("first_peak")]); g["chi_peak_step"] = gstats([r["first_peak"]["step"] for r in rs if r.get("first_peak")])
        g["rise_updates"] = gstats([r["rise"]["updates"] for r in rs if r.get("rise")]); g["rise_points"] = gstats([r["rise"]["n_points"] for r in rs if r.get("rise")])
        g["peak_inside_dense"] = [r.get("peak_inside_dense") for r in rs]; g["kink_inside_dense"] = [r.get("kink_inside_dense") for r in rs]
        L = [r["law"] for r in rs]
        g["k_e_secant_02"] = gstats([l["secant_02"]["k_e"] for l in L if l.get("secant_02")]); g["k_e_secant_01"] = gstats([l["secant_01"]["k_e"] for l in L if l.get("secant_01")])
        g["n_reached_02"] = int(sum(1 for l in L if l.get("secant_02"))); g["k_e_whole_row"] = gstats([l["k_e_whole_row"]["k"] for l in L]); g["k_e_whole_row_resid"] = gstats([l["k_e_whole_row"]["rms_resid"] for l in L])
        g["k_e_whole_row_cvh"] = gstats([l["k_e_whole_row_cvh"]["k"] for l in L]); g["k_e_whole_row_pairs12"] = gstats([l["k_e_whole_row_pairs12"]["k"] for l in L])
        g["k_f_whole_row"] = gstats([l["k_f_whole_row"]["k"] for l in L]); g["k_f_whole_row_resid"] = gstats([l["k_f_whole_row"]["rms_resid"] for l in L]); g["k_f_secant_02"] = gstats([l["secant_02"]["k_f"] for l in L if l.get("secant_02") and l["secant_02"]["k_f"] is not None])
        g["k_e_full_at_secant_02"] = gstats([l["secant_02"].get("k_e_full") for l in L if l.get("secant_02")]); g["k_e_first_order_at_secant_02"] = gstats([l["secant_02"].get("k_e_first_order") for l in L if l.get("secant_02")])
        g["k_e_full_at_secant_01"] = gstats([l["secant_01"].get("k_e_full") for l in L if l.get("secant_01")])
        g["k_e_local_slope"] = gstats([l["local_slope_e01_03"]["k_e"] for l in L if l.get("local_slope_e01_03")]); g["k_f_local_slope"] = gstats([l["local_slope_flips_e01_03"]["k"] for l in L if l.get("local_slope_flips_e01_03")])
        g["e_tot_end"] = gstats([l["e_tot_end"] for l in L]); g["f_exact_end"] = gstats([l["f_exact_end"] for l in L]); g["per_flip_end_over_init"] = gstats([l["per_flip_end_over_init"] for l in L]); g["lin_end_over_init"] = gstats([l["lin_end_over_init"] for l in L])
        g["n_modes_cvh_end"] = [l["n_modes_cvh_end"] for l in L]
        g["pred_k_e_measured_V0"] = gstats([r["predictions"]["k_e_onset_measured_V0"] for r in rs]); g["pred_k_e_bare"] = rs[0]["predictions"]["k_e_onset_bare"]; g["pred_k_e_saturated"] = rs[0]["predictions"]["k_e_saturated_bare"]
        g["r_eff"] = gstats([r["predictions"]["r_eff"] for r in rs]); g["V0_v"] = gstats([r["init"]["V0_v"] for r in rs]); g["V0_h"] = gstats([r["init"]["V0_h"] for r in rs])
        summ[key] = g
    # the control beside the circuit on the same seed
    ctrl = {}
    for r in rows:
        if r["arm"] != "rbm_t":
            continue
        twin = [q for q in rows if q["arm"] == "paper" and q["shape"] == r["shape"] and q["seed"] == r["seed"]]
        if not twin:
            continue
        q = twin[0]; fa, fb = q.get("fits_dense", {}).get("sigma"), r.get("fits_dense", {}).get("sigma")
        ctrl[f"{r['shape']}_s{r['seed']}"] = dict(kink_circuit=fa["breakpoint"] if fa else None, kink_rbm_t=fb["breakpoint"] if fb else None, d_kink=(fb["breakpoint"] - fa["breakpoint"]) if (fa and fb) else None,
                                                  after_circuit=fa["slope_after_rel"] if fa else None, after_rbm_t=fb["slope_after_rel"] if fb else None, d_after=(fb["slope_after_rel"] - fa["slope_after_rel"]) if (fa and fb) else None,
                                                  k_e_circuit=(q["law"]["secant_02"] or q["law"]["secant_01"] or {}).get("k_e"), k_e_rbm_t=(r["law"]["secant_02"] or r["law"]["secant_01"] or {}).get("k_e"),
                                                  k_e_ls_circuit=q["law"]["k_e_whole_row"]["k"], k_e_ls_rbm_t=r["law"]["k_e_whole_row"]["k"], k_f_circuit=q["law"]["k_f_whole_row"]["k"], k_f_rbm_t=r["law"]["k_f_whole_row"]["k"],
                                                  peak_circuit=q["first_peak"]["w"] if q.get("first_peak") else None, peak_rbm_t=r["first_peak"]["w"] if r.get("first_peak") else None)
    return dict(groups=summ, control=ctrl)


def landed_lower_rows():
    """The landed training rows of the ratio-4 pair at N 200 (the dissipation scout's reruns and the non-equilibrium scout's rows, cadence 20) and
    N 500 (the non-equilibrium scout's rows), read with THIS task's readers where their columns allow: the kink (the same window and fit), the heat
    law on the two tracked pairs' mean-absolute product m1 m1h + m2 m2h (Part V's variable; the chain means were not recorded there), the secant at
    0.2 and the whole-row least squares on it, and the flips law on the modes' frozen fraction where the flips were recorded (the N 200 reruns)."""
    out = []
    dirs = []
    for ds, nh in (("planted100", 400), ("planted400", 100)):
        dirs += sorted(d for d in (DISS_ROOT / "runs").glob(f"{ds}_paper_nh{nh}_s*") if (d / "log.txt").exists() and "done" in open(d / "log.txt").read())
    for ds, nh in (("planted250", 1000), ("planted1000", 250)):
        dirs += sorted(d for d in (NONEQ_ROOT / "runs").glob(f"{ds}_paper_nh{nh}_s*") if (d / "log.txt").exists() and "done" in open(d / "log.txt").read())
    for d in dirs:
        S, M, cfg = D.series_of(d)
        if S.get("m1h") is None:
            continue
        rs = NQ.row_summary(d)
        rec = dict(id=d.name, root=d.parent.parent.name, n_v=cfg["n_v"], nh=cfg["nh"], N=cfg["N"], seed=cfg["seed"], steps=int(S["step"][-1]), first_peak=rs.get("first_peak"), window=rs.get("window"))
        st = S["step"]
        if rs.get("window") and rs.get("first_peak"):
            a0 = int(np.searchsorted(st, rs["window"][0])); a1 = int(np.searchsorted(st, rs["first_peak"]["step"])); a2 = min(st.size - 1, a1 + max((a1 - a0) // 2, 5))
            idx = np.arange(a0, a2 + 1); x = S["w1"][idx]; y = S["sigma"][idx]; f = Det.two_segment_fit(x, y)
            if f:
                y0 = float(S["sigma"][0]); f.update(kink_minus_peak=f["breakpoint"] - float(S["w1"][a1]), kink_minus_onset=f["breakpoint"] - 1.0, slope_before_rel=f["slope_before"] / y0, slope_after_rel=f["slope_after"] / y0,
                         slope_factor=(f["slope_after"] / f["slope_before"]) if f["slope_before"] else None, is_kink=bool(f["slope_before"] != 0 and np.sign(f["slope_after"]) == np.sign(f["slope_before"]) and abs(f["slope_after"] / f["slope_before"]) >= 3.0))
            rec["fit_sigma"] = f
        yl = S["lin"] / S["lin"][0]; e12 = S["m1"] * S["m1h"] + S["m2"] * S["m2h"]
        ok = np.isfinite(yl) & np.isfinite(e12)
        A = np.vstack([e12[ok], np.ones(ok.sum())]).T; cc, *_ = np.linalg.lstsq(A, yl[ok], rcond=None)
        rec["k_e_whole_row_pairs12"] = float(-cc[0])
        for name, thr in (("secant_02", E_SECANT), ("secant_01", E_SECANT_LOW)):
            j = np.where(e12 >= thr)[0]
            rec[f"k_e_{name}_pairs12"] = float((1 - yl[j[0]]) / e12[j[0]]) if j.size else None
        sel = (e12 >= 0.1) & (e12 <= 0.3) & ok
        rec["k_e_local_pairs12"] = float(-np.polyfit(e12[sel], yl[sel], 1)[0]) if sel.sum() >= 4 else None
        rec["e12_end"] = float(e12[-1])
        if "flips" in S:
            fl = S["flips"] / S["flips"][0]; fm = (cfg["n_v"] * (S["m1"] ** 2 + S["m2"] ** 2) + cfg["nh"] * (S["m1h"] ** 2 + S["m2h"] ** 2)) / (cfg["n_v"] + cfg["nh"])
            A = np.vstack([fm, np.ones(fm.size)]).T; cf, *_ = np.linalg.lstsq(A, fl, rcond=None); rec["k_f_whole_row_modes"] = float(-cf[0])
            j = np.where(e12 >= E_SECANT)[0]; rec["k_f_secant_02_modes"] = float((1 - fl[j[0]]) / fm[j[0]]) if j.size and fm[j[0]] > 0 else None
        out.append(rec)
    groups = {}
    for r in out:
        groups.setdefault(f"{r['n_v']}_{r['nh']}", []).append(r)
    summ = {}
    for key, rs in groups.items():
        F = [r.get("fit_sigma") for r in rs if r.get("fit_sigma")]
        summ[key] = dict(n_v=rs[0]["n_v"], nh=rs[0]["nh"], N=rs[0]["N"], n=len(rs), roots=sorted({r["root"] for r in rs}), seeds=[r["seed"] for r in rs],
                         kink_minus_peak=gstats([f["kink_minus_peak"] for f in F]), kink_minus_onset=gstats([f["kink_minus_onset"] for f in F]), slope_before_rel=gstats([f["slope_before_rel"] for f in F]),
                         slope_after_rel=gstats([f["slope_after_rel"] for f in F]), slope_factor=gstats([f["slope_factor"] for f in F]), n_kink=int(sum(1 for f in F if f["is_kink"])),
                         chi_peak_w=gstats([r["first_peak"]["w"] for r in rs if r.get("first_peak")]),
                         k_e_whole_row_pairs12=gstats([r["k_e_whole_row_pairs12"] for r in rs]), k_e_secant_02_pairs12=gstats([r["k_e_secant_02_pairs12"] for r in rs]), k_e_secant_01_pairs12=gstats([r["k_e_secant_01_pairs12"] for r in rs]),
                         k_e_local_pairs12=gstats([r["k_e_local_pairs12"] for r in rs]), n_reached_02=int(sum(1 for r in rs if r["k_e_secant_02_pairs12"] is not None)), e12_end=gstats([r["e12_end"] for r in rs]),
                         k_f_whole_row_modes=gstats([r.get("k_f_whole_row_modes") for r in rs]), k_f_secant_02_modes=gstats([r.get("k_f_secant_02_modes") for r in rs]))
    return dict(rows=out, groups=summ)


def landed_part3_groups():
    """The landed training-row readings at N 200 to 500 (Part V's analysis.json part3.groups: the first kink and the law on the paper rows) for the ladder's lower rungs."""
    p = DISS_ROOT / "analysis.json"
    if not p.exists():
        return {}
    an = jload(p); out = {}
    for key, g in an.get("part3", {}).get("groups", {}).items():
        if g["n_v"] == g["nh"]:
            continue
        f = g["first"]
        out[key] = dict(n_v=g["n_v"], nh=g["nh"], N=g["N"], n=g["n"], kink_minus_peak=f.get("kink_minus_peak"), kink_minus_onset=f.get("kink_minus_onset"), slope_after_rel=f.get("slope_after_rel"), slope_before_rel=f.get("slope_before_rel"),
                        slope_factor=f.get("slope_factor"), chi_peak_w=f.get("chi_peak_w"), k_e_mv_mh=(g.get("m2_law_alt", {}).get("lin", {}).get("mv_mh", {}) or {}).get("k"), k_f_frozen=(g.get("m2_law_alt", {}).get("flips", {}).get("frozen", {}) or {}).get("k"),
                        source="results/e4_rkm_dissipation/analysis.json part3.groups")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# analysis: Part 2
# ---------------------------------------------------------------------------------------------------------------------
def fwhm_interp(w, dd):
    """The full width at half depth of a dip series by linear interpolation of the half-depth crossings on either side of the minimum (Part AA rule i)."""
    j = int(np.argmin(dd)); depth = float(dd[j]); half = depth / 2
    if depth >= 0:
        return dict(depth=depth, w=float(w[j]), fwhm=float("nan"), left=None, right=None)
    left = right = None
    for i in range(j, 0, -1):
        if dd[i - 1] > half >= dd[i]:
            left = float(w[i - 1] + (w[i] - w[i - 1]) * (half - dd[i - 1]) / (dd[i] - dd[i - 1])); break
    for i in range(j, w.size - 1):
        if dd[i] <= half < dd[i + 1]:
            right = float(w[i] + (w[i + 1] - w[i]) * (half - dd[i]) / (dd[i + 1] - dd[i])); break
    return dict(depth=depth, w=float(w[j]), fwhm=(right - left) if (left is not None and right is not None) else float("nan"), left=left, right=right)


def static_law(rec):
    """The heat and flips laws on a static scan (a training-free reading of the coefficients against N): the secant coefficients k_e = (1 - Q / Q_0) / e
    and k_f = (1 - F / F_0) / f at e = 0.1 and 0.2 (linear interpolation in e over the scan's monotone part above the critical point), the local slope of
    Q / Q_0 against e for e in 0.1 to 0.3, and Part X's full and first-order forms at the same points (the per-layer V0 from the init)."""
    rows = sorted(rec["rows"], key=lambda r: r["weff"]); nv, nh = rec["n_v"], rec["n_h"]
    init = next(r for r in rows if r["w_target"] == 0.0); Q0 = init["fluct_v"] - init["fluct_h"]; F0 = init["flips"]; V0_v, V0_h = init["var_av"], init["var_ah"]
    if nv == nh or Q0 == 0:
        return None
    w = np.array([r["weff"] for r in rows]); mv = np.array([r["m_v"] for r in rows]); mh = np.array([r["m_h"] for r in rows]); e = mv * mh
    q = np.array([(r["fluct_v"] - r["fluct_h"]) / Q0 for r in rows]); fl = np.array([r["flips"] / F0 for r in rows]); f = (nv * mv ** 2 + nh * mh ** 2) / (nv + nh)
    Qf = T.heat_formula(mv[:, None], mh[:, None], nv, nh, V0_v, V0_h); Ql = T.heat_linear(mv[:, None], mh[:, None], nv, nh, V0_v=V0_v, V0_h=V0_h)
    out = dict(e_max=float(e.max()))
    o = np.argsort(e); em = np.maximum.accumulate(e[o])
    for thr in (0.1, 0.2, 0.3):
        if e.max() < thr:
            out[f"at_e{thr}"] = None; continue
        qi = float(np.interp(thr, em, q[o])); fi = float(np.interp(thr, em, fl[o])); ff = float(np.interp(thr, em, f[o])); Qfi = float(np.interp(thr, em, Qf[o])); Qli = float(np.interp(thr, em, Ql[o])); wi = float(np.interp(thr, em, w[o]))
        out[f"at_e{thr}"] = dict(w=wi, Q_over_Q0=qi, k_e=(1 - qi) / thr, k_f=(1 - fi) / ff if ff > 0 else None, Q_full=Qfi, k_e_full=(1 - Qfi) / thr, Q_first_order=Qli, k_e_first_order=(1 - Qli) / thr, f=ff)
    sel = (e >= 0.1) & (e <= 0.3)
    if sel.sum() >= 3:
        c = np.polyfit(e[sel], q[sel], 1); cf = np.polyfit(e[sel], fl[sel], 1); out["local_slope_e01_03"] = dict(k_e=float(-c[0]), intercept=float(c[1]), k_f_on_e=float(-cf[0]), n=int(sel.sum()))
    else:
        out["local_slope_e01_03"] = None
    return out


def static_files(root=None):
    root = root or ROOT
    return sorted(p for p in (root / "static").glob("static_*_s*.json") if ".partial" not in p.name)


def static_reading(p):
    rec = jload(p); s = Det.part3_file_summary(rec)
    w = np.array(s["series"]["w"])
    for form in ("linear", "full", "crit"):
        if s.get("dip") and s["dip"].get(form):
            dd = np.array(s["series"][f"dip_{form}"]); s["dip"][form]["interp"] = fwhm_interp(w, dd)
    for layer in ("v", "h"):
        dd = -np.array(s["series"][f"dip_phi_{layer}"]); s["layer_enh"][layer]["interp"] = fwhm_interp(w, dd)      # the rise as a dip of the negative
    s["file"] = str(p.relative_to(ROOT.parent.parent)) if str(p).startswith(str(ROOT.parent.parent)) else str(p); s["bulk_edge"] = rec.get("bulk_edge"); s["n_points"] = len(rec["rows"]); s["grid"] = "0.005"
    s["law"] = static_law(rec)
    s["seconds"] = rec.get("seconds"); s["seconds_per_point"] = gstats([r["seconds"] for r in rec["rows"]])
    return s


def part2_summary():
    """The fine-grid files and the detector's 0.02-grid files at the same shapes: per (N, direction) the dip's depth and width, the rises, the
    critical point, and the power fits against N."""
    files = {"fine": [static_reading(p) for p in static_files()], "coarse": []}
    for p in static_files(DET_ROOT):
        rec = jload(p)
        if (rec["n_v"], rec["n_h"]) in {sh for L in STATIC_SHAPES.values() for sh in L}:
            s = static_reading(p); s["grid"] = "0.02 (0.01 across the dip at N >= 1600)"; s["file"] = str(p); files["coarse"].append(s)
    out = dict(files=files, groups={})
    for grid, fl in files.items():
        groups = {}
        for s in fl:
            if s["diagonal"]:
                continue
            key = "vlarge" if s["n_v"] > s["n_h"] else "hlarge"
            groups.setdefault(key, {}).setdefault(int(round(s["N"])), []).append(s)
        for key, byN in groups.items():
            rows = []
            for N in sorted(byN):
                ss = byN[N]
                rows.append(dict(N=N, n_v=ss[0]["n_v"], n_h=ss[0]["n_h"], n=len(ss), crit_w=gstats([s["crit"]["w"] for s in ss]), chi_within_v_peak=gstats([s["crit"]["chi_within_v"] for s in ss]),
                                 depth_linear=gstats([-s["dip"]["linear"]["depth"] for s in ss]), depth_full=gstats([-s["dip"]["full"]["depth"] for s in ss]), depth_crit=gstats([-s["dip"]["crit"]["depth"] for s in ss]),
                                 dip_w=gstats([s["dip"]["linear"]["w"] for s in ss]), half_width_grid=gstats([s["dip"]["linear"]["half_width_w"] / 2 for s in ss]), half_width_interp=gstats([s["dip"]["linear"]["interp"]["fwhm"] / 2 for s in ss]),
                                 half_width_full_interp=gstats([s["dip"]["full"]["interp"]["fwhm"] / 2 for s in ss]),
                                 rise_v=gstats([s["layer_enh"]["v"]["height"] for s in ss]), rise_h=gstats([s["layer_enh"]["h"]["height"] for s in ss]), rise_v_width=gstats([s["layer_enh"]["v"]["interp"]["fwhm"] / 2 for s in ss]), rise_h_width=gstats([s["layer_enh"]["h"]["interp"]["fwhm"] / 2 for s in ss]),
                                 slope_before=gstats([s.get("slope_before") for s in ss]), slope_after=gstats([s.get("slope_after") for s in ss]), se_at_min=gstats([s["dip"]["linear"]["se_at_min"] for s in ss]), Q0=gstats([s["Q0"] for s in ss]),
                                 mf_far=gstats([s["mf_check"]["max_abs_dip_full_far"] for s in ss]), seconds_per_point=gstats([s["seconds_per_point"]["mean"] for s in ss if s.get("seconds_per_point")]),
                                 k_e_at_e02=gstats([s["law"]["at_e0.2"]["k_e"] for s in ss if s.get("law") and s["law"].get("at_e0.2")]), k_e_full_at_e02=gstats([s["law"]["at_e0.2"]["k_e_full"] for s in ss if s.get("law") and s["law"].get("at_e0.2")]),
                                 k_e_at_e01=gstats([s["law"]["at_e0.1"]["k_e"] for s in ss if s.get("law") and s["law"].get("at_e0.1")]), k_f_at_e02=gstats([s["law"]["at_e0.2"]["k_f"] for s in ss if s.get("law") and s["law"].get("at_e0.2")]),
                                 k_e_local=gstats([s["law"]["local_slope_e01_03"]["k_e"] for s in ss if s.get("law") and s["law"].get("local_slope_e01_03")]), e_max=gstats([s["law"]["e_max"] for s in ss if s.get("law")])))
            Ns = [r["N"] for r in rows]
            fits = {}
            for q in ("depth_linear", "depth_full", "depth_crit", "half_width_grid", "half_width_interp", "half_width_full_interp", "rise_v", "rise_h", "rise_v_width", "rise_h_width", "chi_within_v_peak"):
                fits[q] = Det.power_fit(Ns, [r[q]["mean"] if r[q] else np.nan for r in rows])
            fits["crit_w_minus_1"] = Det.power_fit(Ns, [r["crit_w"]["mean"] - 1.0 for r in rows]); fits["slope_before"] = Det.power_fit(Ns, [-r["slope_before"]["mean"] if r["slope_before"] else np.nan for r in rows])
            out["groups"][f"{grid}_{key}"] = dict(grid=grid, direction=key, rows=rows, fits=fits)
    # the fine grid with the coarse N 400 and N 2000 files pooled per N (the same shapes, the same realizations where the seeds coincide: the fine files are the reader of record)
    return out


def pooled_power_fit(points):
    """One exponent over several groups: log y = log A_g - b log N with a free intercept per group, ordinary least squares over every point
    (realization, not the per-N mean); returns b, its standard error from the residuals and the per-group A."""
    pts = [(g, float(N), float(y)) for g, N, y in points if y is not None and np.isfinite(y) and y > 0]
    groups = sorted({g for g, _, _ in pts})
    if len(pts) < len(groups) + 2:
        return dict(b=None)
    X = np.zeros((len(pts), 1 + len(groups))); Y = np.zeros(len(pts))
    for i, (g, N, y) in enumerate(pts):
        X[i, 0] = -math.log(N); X[i, 1 + groups.index(g)] = 1.0; Y[i] = math.log(y)
    c, res, *_ = np.linalg.lstsq(X, Y, rcond=None); dof = len(pts) - X.shape[1]
    r = Y - X @ c; s2 = float(r @ r / dof) if dof > 0 else float("nan"); cov = s2 * np.linalg.inv(X.T @ X)
    return dict(b=float(c[0]), b_se=float(math.sqrt(max(cov[0, 0], 0))), A={g: float(math.exp(c[1 + k])) for k, g in enumerate(groups)}, n=len(pts), dof=int(dof), rms_resid_log=float(math.sqrt(s2)) if dof > 0 else None)


def linear_trend(xs, ys):
    """y = a + c log10(N) by least squares over every row (the size trend of a reading that should be size-free): the slope per decade with its standard error."""
    x = np.log10(np.asarray(xs, float)); y = np.asarray(ys, float); ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0:
        return dict(c=None)
    A = np.vstack([x, np.ones(x.size)]).T; c, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ c; dof = x.size - 2
    cov = float(r @ r / dof) * np.linalg.inv(A.T @ A)
    return dict(per_decade=float(c[0]), per_decade_se=float(math.sqrt(max(cov[0, 0], 0))), at_N1000=float(c[1] + 3 * c[0]), n=int(x.size))


def size_fits(p1, p2, rows):
    """The ladder's size readings: (a) the static dip's depth, half width and per-layer rises with ONE exponent over both directions and every
    realization (per-direction intercepts), fine grid; (b) the training rows' kink minus peak as a power of N and the size-free readings' trends per
    decade of N over every paper row at N 1000 to 4000 and with the landed lower rungs (N 200, 500) re-read by this task's readers; (c) the w_eff
    resolution of the dense cadence at each row's first chi peak (the w_eff step between consecutive dense checkpoints there)."""
    out = {}
    fine = p2.get("files", {}).get("fine", []) if p2 else []
    pts = {}
    for s in fine:
        if s["diagonal"]:
            continue
        g = "vlarge" if s["n_v"] > s["n_h"] else "hlarge"; N = s["N"]
        pts.setdefault("depth_linear", []).append((g, N, -s["dip"]["linear"]["depth"]))
        pts.setdefault("depth_full", []).append((g, N, -s["dip"]["full"]["depth"]))
        pts.setdefault("half_width_interp", []).append((g, N, s["dip"]["linear"]["interp"]["fwhm"] / 2))
        pts.setdefault("rise_v", []).append((g, N, s["layer_enh"]["v"]["height"])); pts.setdefault("rise_h", []).append((g, N, s["layer_enh"]["h"]["height"]))
        pts.setdefault("crit_w_minus_1", []).append((g, N, s["crit"]["w"] - 1.0))
    out["static_pooled"] = {k: pooled_power_fit(v) for k, v in pts.items()}
    coarse = p2.get("files", {}).get("coarse", []) if p2 else []
    cp = [("vlarge" if s["n_v"] > s["n_h"] else "hlarge", s["N"], -s["dip"]["linear"]["depth"]) for s in coarse if not s["diagonal"]]
    out["static_pooled_coarse_depth"] = pooled_power_fit(cp)
    paper = [r for r in rows if r["arm"] == "paper" and r.get("fits_dense", {}).get("sigma")]
    lower = [r for r in p1.get("landed_lower_rows", {}).get("rows", []) if r.get("fit_sigma")]
    def coll(fn_new, fn_low=None):
        P = [(("vlarge" if r["n_v"] > r["nh"] else "hlarge"), r["N"], fn_new(r)) for r in paper]
        L = [(("vlarge" if r["n_v"] > r["nh"] else "hlarge"), r["N"], fn_low(r)) for r in lower] if fn_low else []
        return P, L
    P, L = coll(lambda r: -r["fits_dense"]["sigma"]["kink_minus_peak"], lambda r: -r["fit_sigma"]["kink_minus_peak"])
    out["kink_below_peak_power"] = dict(rows_N1000_4000=pooled_power_fit(P), with_lower_rungs=pooled_power_fit(P + L))
    trends = {}
    for name, fn, fl in (("kink_minus_onset", lambda r: r["fits_dense"]["sigma"]["kink_minus_onset"], lambda r: r["fit_sigma"]["kink_minus_onset"]),
                         ("kink_w", lambda r: r["fits_dense"]["sigma"]["breakpoint"], lambda r: r["fit_sigma"]["breakpoint"]),
                         ("chi_peak_w", lambda r: r["first_peak"]["w"], lambda r: r["first_peak"]["w"] if r.get("first_peak") else np.nan),
                         ("after_slope", lambda r: r["fits_dense"]["sigma"]["slope_after_rel"], lambda r: r["fit_sigma"]["slope_after_rel"]),
                         ("k_e_secant_02", lambda r: (r["law"].get("secant_02") or {}).get("k_e", np.nan), lambda r: r["k_e_secant_02_pairs12"] if r["k_e_secant_02_pairs12"] is not None else np.nan),
                         ("k_f_whole_row", lambda r: r["law"]["k_f_whole_row"]["k"], None)):
        P, L = coll(fn, fl)
        trends[name] = dict(rows_N1000_4000=linear_trend([p[1] for p in P], [p[2] for p in P]),
                            with_lower_rungs=linear_trend([p[1] for p in P + L], [p[2] for p in P + L]) if L else None)
    out["trends"] = trends
    res = {}
    S_all = jload(ROOT / "series.json") if (ROOT / "series.json").exists() else {}
    for r in rows:
        S = S_all.get(r["id"])
        if not S or not r.get("first_peak"):
            continue
        st = np.asarray(S["step"]); w = np.asarray(S["w1"]); j = int(np.argmin(np.abs(st - r["first_peak"]["step"])))
        lo, hi = max(j - 1, 0), min(j + 1, st.size - 1)
        res[r["id"]] = dict(dw_per_checkpoint=float((w[hi] - w[lo]) / max(hi - lo, 1)), steps_per_checkpoint=float((st[hi] - st[lo]) / max(hi - lo, 1)))
    out["cadence_resolution_at_peak"] = res
    return out


# ---------------------------------------------------------------------------------------------------------------------
# analyze, tables, figures
# ---------------------------------------------------------------------------------------------------------------------
def cmd_analyze(a):
    rows = []
    (ROOT / "rows").mkdir(parents=True, exist_ok=True)
    for d in finished_rows(include_pilots=True):
        r = row_reading(d)
        r["is_pilot"] = "pilot" in d.name
        jdump({k: v for k, v in r.items() if k != "_series"}, ROOT / "rows" / f"{d.name}.json")
        rows.append(r)
    main_rows = [r for r in rows if not r["is_pilot"]]
    p1 = part1_summary(main_rows)
    p1["pilots"] = {r["id"]: {k: r[k] for k in ("first_peak", "rise", "law", "fits_dense", "fits_20") if k in r} for r in rows if r["is_pilot"]}
    p1["landed_lower_rungs"] = landed_part3_groups()
    p1["landed_lower_rows"] = landed_lower_rows()
    p2 = part2_summary() if (ROOT / "static").exists() else {}
    d = jload(ROOT / "declared.json")
    clauses = clause_readings(p1, p2, d)
    jdump({r["id"]: r["_series"] for r in rows}, ROOT / "series.json")
    an = dict(analyzed_at=utcnow(), part1=p1, part2=p2, part3=size_fits(p1, p2, main_rows), clauses=clauses, n_rows=len(main_rows), n_pilots=len(rows) - len(main_rows))
    jdump(an, ROOT / "analysis.json")
    write_tables(an)
    print("analyzed", len(main_rows), "rows,", len(rows) - len(main_rows), "pilots,", sum(len(v) for v in p2.get("files", {}).values()) if p2 else 0, "static files")


def inband(x, band):
    return None if x is None else bool(band[0] <= x <= band[1])


def clause_readings(p1, p2, d):
    P = d["predictions"]; out = {}
    G = p1["groups"]
    for key, g in G.items():
        if g["arm"] != "paper":
            continue
        fam = family_of(g["shape"]); fd = g.get("fits_dense_sigma") or {}; f20 = g.get("fits_20_sigma") or {}
        c = dict(N=g["N"], n=g["n"])
        c["P1_kink_minus_peak_mean"] = fd.get("kink_minus_peak", {}).get("mean") if fd.get("kink_minus_peak") else None
        c["P1_met_mean"] = inband(c["P1_kink_minus_peak_mean"], P["P1_kink_location"]["band_kink_minus_peak"])
        c["P1_kink_minus_onset_mean"] = fd.get("kink_minus_onset", {}).get("mean") if fd.get("kink_minus_onset") else None
        c["P1_onset_met_mean"] = inband(c["P1_kink_minus_onset_mean"], P["P1_kink_location"]["band_kink_minus_onset"])
        c["P2_after_slope_dense"] = fd.get("slope_after_rel", {}).get("mean") if fd.get("slope_after_rel") else None
        c["P2_after_slope_20"] = f20.get("slope_after_rel", {}).get("mean") if f20.get("slope_after_rel") else None
        c["P2_after_met_dense"] = inband(c["P2_after_slope_dense"], P["P2_after_slope"]["band_after_slope"]); c["P2_after_met_20"] = inband(c["P2_after_slope_20"], P["P2_after_slope"]["band_after_slope"])
        c["P2_before_slope_20"] = f20.get("slope_before_rel", {}).get("mean") if f20.get("slope_before_rel") else None
        c["P2_before_met_20"] = (abs(c["P2_before_slope_20"]) <= P["P2_after_slope"]["band_before_slope_magnitude_max"][fam]) if c["P2_before_slope_20"] is not None else None
        c["P2_slope_factor_20"] = f20.get("slope_factor", {}).get("mean") if f20.get("slope_factor") else None
        c["P2_factor_met_20"] = (c["P2_slope_factor_20"] >= P["P2_after_slope"]["slope_factor_min"][fam]) if c["P2_slope_factor_20"] is not None else None
        c["P2_n_kink_dense"] = fd.get("n_kink"); c["P2_n_kink_20"] = f20.get("n_kink")
        c["P3_k_e_secant_02"] = g["k_e_secant_02"]["mean"] if g.get("k_e_secant_02") else None; c["P3_n_reached_02"] = g["n_reached_02"]
        c["P3_k_e_secant_01"] = g["k_e_secant_01"]["mean"] if g.get("k_e_secant_01") else None
        c["P3_k_e_whole_row"] = g["k_e_whole_row"]["mean"] if g.get("k_e_whole_row") else None
        c["P3_pred_measured_V0"] = g["pred_k_e_measured_V0"]["mean"] if g.get("pred_k_e_measured_V0") else None
        c["P3_secant_met"] = (abs(c["P3_k_e_secant_02"] - c["P3_pred_measured_V0"]) <= 0.3) if (c["P3_k_e_secant_02"] is not None and c["P3_pred_measured_V0"] is not None) else None
        c["P3_whole_row_met"] = inband(c["P3_k_e_whole_row"], P["P3_k_e"]["band_whole_row"])
        c["P4_k_f"] = g["k_f_whole_row"]["mean"] if g.get("k_f_whole_row") else None; c["P4_met"] = inband(c["P4_k_f"], P["P4_k_f"]["band"])
        out[key] = c
    # P5: the control
    out["P5_control"] = {}
    tol = P["P5_control"]["tolerances"]
    for key, c in p1.get("control", {}).items():
        out["P5_control"][key] = dict(d_kink=c["d_kink"], kink_met=(abs(c["d_kink"]) <= tol["kink"]) if c["d_kink"] is not None else None, d_after=c["d_after"], after_met=(abs(c["d_after"]) <= tol["after_slope"]) if c["d_after"] is not None else None,
                                      d_k_e=(c["k_e_rbm_t"] - c["k_e_circuit"]) if (c["k_e_rbm_t"] is not None and c["k_e_circuit"] is not None) else None, d_k_f=c["k_f_rbm_t"] - c["k_f_circuit"])
        out["P5_control"][key]["k_e_met"] = (abs(out["P5_control"][key]["d_k_e"]) <= tol["k_e"]) if out["P5_control"][key]["d_k_e"] is not None else None
        out["P5_control"][key]["k_f_met"] = abs(out["P5_control"][key]["d_k_f"]) <= tol["k_f"]
    # P6: the static exponents
    out["P6_static"] = {}
    for key, g in p2.get("groups", {}).items():
        if not key.startswith("fine"):
            continue
        f = g["fits"]; pr = P["P6_static_dip"]
        rows = {r["N"]: r for r in g["rows"]}
        out["P6_static"][key] = dict(depth_exponent=f["depth_linear"].get("b"), depth_exponent_se=f["depth_linear"].get("b_se"), depth_met=inband(f["depth_linear"].get("b"), pr["band_depth_exponent"]),
                                     width_exponent=f["half_width_interp"].get("b"), width_exponent_se=f["half_width_interp"].get("b_se"), width_met=inband(f["half_width_interp"].get("b"), pr["band_width_exponent"]),
                                     rise_v_exponent=f["rise_v"].get("b"), rise_h_exponent=f["rise_h"].get("b"), rise_met=inband(f["rise_v"].get("b"), pr["band_rise_exponent"]) and inband(f["rise_h"].get("b"), pr["band_rise_exponent"]),
                                     depth_N400=rows[400]["depth_linear"]["mean"] if 400 in rows else None, depth_N400_met=(rows[400]["depth_linear"]["mean"] >= pr["depth_N400_min"]) if 400 in rows else None,
                                     depth_N2000=rows[2000]["depth_linear"]["mean"] if 2000 in rows else None, depth_N2000_met=inband(rows[2000]["depth_linear"]["mean"], pr["depth_N2000_band"]) if 2000 in rows else None,
                                     crit_exponent=f["crit_w_minus_1"].get("b"))
    return out


def f3(x, fmt="{:.3g}"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return fmt.format(x)


def gs(g, fmt="{:.3g}", rng=True):
    if not g:
        return "-"
    s = fmt.format(g["mean"])
    if rng and g["n"] > 1:
        s += f" ({fmt.format(g['min'])} to {fmt.format(g['max'])})"
    return s


def write_tables(an):
    L = ["# Tables (task clln-e4-rkm-dissip-size)", "", f"Analyzed {an['analyzed_at']}; every number from `results/e4_rkm_dissip_size/analysis.json` (the per-row records under `rows/`).", ""]
    G = an["part1"]["groups"]
    L += ["## Part 1 a. The kink on the training rows (sigma per spin against w_eff along u1; the dense series; shape means with the seed range)", "",
          "| shape | N | arm | n | chi peak w_eff | kink w_eff | kink minus peak | kink minus onset | slope before / sigma_init | slope after / sigma_init | factor | kinks (clause) | z | sigma at peak / init | rise updates (points) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(G, key=lambda k: (G[k]["N"], G[k]["shape"], G[k]["arm"])):
        g = G[key]; f = g.get("fits_dense_sigma") or {}
        L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['arm']} | {g['n']} | {gs(g.get('chi_peak_w'))} | {gs(f.get('kink_w'))} | {gs(f.get('kink_minus_peak'))} | {gs(f.get('kink_minus_onset'))} | {gs(f.get('slope_before_rel'))} | {gs(f.get('slope_after_rel'))} | {gs(f.get('slope_factor'))} | {f.get('n_kink', '-')} of {g['n']} | {gs(f.get('z'), '{:.0f}')} | {gs(f.get('peak_over_init'))} | {gs(g.get('rise_updates'), '{:.0f}')} ({gs(g.get('rise_points'), '{:.0f}')}) |")
    L += ["", "## Part 1 b. The same fits on the cadence-20 subsample (the landed rows' cadence)", "",
          "| shape | N | arm | kink minus peak | slope before / sigma_init | slope after / sigma_init | factor | kinks | points |", "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(G, key=lambda k: (G[k]["N"], G[k]["shape"], G[k]["arm"])):
        g = G[key]; f = g.get("fits_20_sigma") or {}
        L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['arm']} | {gs(f.get('kink_minus_peak'))} | {gs(f.get('slope_before_rel'))} | {gs(f.get('slope_after_rel'))} | {gs(f.get('slope_factor'))} | {f.get('n_kink', '-')} of {g['n']} | {gs(f.get('n_points'), '{:.0f}')} |")
    L += ["", "## Part 1 c. The readings a chip has: the kink on sigma_lin, q_v, q_h, the flips and sigma per flip (dense; kink minus peak and after-slope over the init)", "",
          "| shape | N | arm | lin: kink minus peak, after | q_v | q_h | flips | per flip |", "|---|---|---|---|---|---|---|---|"]
    for key in sorted(G, key=lambda k: (G[k]["N"], G[k]["shape"], G[k]["arm"])):
        g = G[key]
        cells = []
        for name in ("lin", "q_v", "q_h", "flips", "per_flip"):
            f = g.get(f"fits_dense_{name}") or {}
            cells.append(f"{gs(f.get('kink_minus_peak'), rng=False)}, {gs(f.get('slope_after_rel'), rng=False)}")
        L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['arm']} | " + " | ".join(cells) + " |")
    L += ["", "## Part 1 d. The heat law and the flips law", "",
          "| shape | N | arm | n | k_e secant at e_tot 0.2 (rows reaching it) | k_e secant at 0.1 | k_e whole row on e_tot (rms) | k_e on the basis-free sum | k_e on the two-pair product | prediction (measured V0) | bare | k_f whole row on f_exact (rms) | k_f secant | e_tot end | f_exact end | per flip end / init | modes at end |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(G, key=lambda k: (G[k]["N"], G[k]["shape"], G[k]["arm"])):
        g = G[key]
        L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['arm']} | {g['n']} | {gs(g.get('k_e_secant_02'))} ({g.get('n_reached_02')}) | {gs(g.get('k_e_secant_01'))} | {gs(g.get('k_e_whole_row'))} ({gs(g.get('k_e_whole_row_resid'), rng=False)}) | {gs(g.get('k_e_whole_row_cvh'))} | {gs(g.get('k_e_whole_row_pairs12'))} | {gs(g.get('pred_k_e_measured_V0'), rng=False)} | {f3(g.get('pred_k_e_bare'))} | {gs(g.get('k_f_whole_row'))} ({gs(g.get('k_f_whole_row_resid'), rng=False)}) | {gs(g.get('k_f_secant_02'))} | {gs(g.get('e_tot_end'))} | {gs(g.get('f_exact_end'))} | {gs(g.get('per_flip_end_over_init'))} | {g.get('n_modes_cvh_end')} |")
    if an["part1"].get("control"):
        L += ["", "## Part 1 e. The matched probit RBM beside the circuit (the same seed)", "", "| shape, seed | kink circuit / rbm_t (difference) | after-slope circuit / rbm_t | k_e secant circuit / rbm_t | k_e whole row | k_f | chi peak w circuit / rbm_t |", "|---|---|---|---|---|---|---|"]
        for key, c in an["part1"]["control"].items():
            L.append(f"| {key} | {f3(c['kink_circuit'])} / {f3(c['kink_rbm_t'])} ({f3(c['d_kink'])}) | {f3(c['after_circuit'])} / {f3(c['after_rbm_t'])} | {f3(c['k_e_circuit'])} / {f3(c['k_e_rbm_t'])} | {f3(c['k_e_ls_circuit'])} / {f3(c['k_e_ls_rbm_t'])} | {f3(c['k_f_circuit'])} / {f3(c['k_f_rbm_t'])} | {f3(c['peak_circuit'])} / {f3(c['peak_rbm_t'])} |")
    if an["part1"].get("landed_lower_rungs"):
        L += ["", "## Part 1 f. The landed lower rungs (Part V, results/e4_rkm_dissipation/analysis.json part3.groups; cadence 20)", "", "| shape | N | n | kink minus peak | kink minus onset | before | after | factor | k_e on m_v m_h | k_f on the frozen fraction |", "|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in sorted(an["part1"]["landed_lower_rungs"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
            L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['n']} | {gs(g['kink_minus_peak'])} | {gs(g['kink_minus_onset'])} | {gs(g['slope_before_rel'], rng=False)} | {gs(g['slope_after_rel'], rng=False)} | {gs(g['slope_factor'], rng=False)} | {gs(g['k_e_mv_mh'])} | {gs(g['k_f_frozen'])} |")
    if an["part1"].get("landed_lower_rows", {}).get("groups"):
        L += ["", "## Part 1 g. The landed lower rungs re-read with this task's readers (cadence 20; the heat law on Part V's variable m1 m1h + m2 m2h, the flips law on the modes' frozen fraction where the flips were recorded)", "",
              "| shape | N | n | roots | chi peak w | kink minus peak | kink minus onset | before | after | factor | kinks | k_e secant 0.2 (rows) | secant 0.1 | whole row | local 0.1 to 0.3 | k_f whole row | k_f secant |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in sorted(an["part1"]["landed_lower_rows"]["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
            L.append(f"| ({g['n_v']}, {g['nh']}) | {g['N']:.0f} | {g['n']} | {', '.join(g['roots'])} | {gs(g['chi_peak_w'])} | {gs(g['kink_minus_peak'])} | {gs(g['kink_minus_onset'])} | {gs(g['slope_before_rel'], rng=False)} | {gs(g['slope_after_rel'])} | {gs(g['slope_factor'], rng=False)} | {g['n_kink']} of {g['n']} | {gs(g['k_e_secant_02_pairs12'])} ({g['n_reached_02']}) | {gs(g['k_e_secant_01_pairs12'])} | {gs(g['k_e_whole_row_pairs12'])} | {gs(g['k_e_local_pairs12'])} | {gs(g['k_f_whole_row_modes'])} | {gs(g['k_f_secant_02_modes'])} |")
    if an.get("part2", {}).get("groups"):
        L += ["", "## Part 2. The static critical rounding (the dip of Q / Q_0 below the first-order mean-field form; per N means with the realization range)", "",
              "| grid | direction | N | (N_v, N_h) | n | critical w_eff | chi_within v at it | dip depth (of Q_0) | dip position | half width: grid / interpolated | rise v / h | before-slope | mean-field check far | s per point |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in an["part2"]["groups"].items():
            for r in g["rows"]:
                L.append(f"| {g['grid']} | {g['direction']} | {r['N']} | ({r['n_v']}, {r['n_h']}) | {r['n']} | {gs(r['crit_w'], '{:.4f}')} | {gs(r['chi_within_v_peak'])} | {gs(r['depth_linear'])} | {gs(r['dip_w'], '{:.3f}')} | {gs(r['half_width_grid'])} / {gs(r['half_width_interp'])} | {gs(r['rise_v'], rng=False)} / {gs(r['rise_h'], rng=False)} | {gs(r['slope_before'])} | {gs(r['mf_far'], rng=False)} | {gs(r['seconds_per_point'], '{:.0f}', rng=False)} |")
        L += ["", "### Power fits y = A N^(-b) over the per-N means", "", "| grid | direction | depth (linear) | depth (full) | half width (grid) | half width (interp) | half width (full, interp) | rise v | rise h | rise v width | rise h width | critical w minus 1 | before-slope |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for key, g in an["part2"]["groups"].items():
            f = g["fits"]
            def pf(q):
                x = f.get(q, {})
                return f"{f3(x.get('b'))} +- {f3(x.get('b_se'), '{:.2g}')} (A {f3(x.get('A'))})" if x.get("b") is not None else "-"
            L.append(f"| {g['grid']} | {g['direction']} | {pf('depth_linear')} | {pf('depth_full')} | {pf('half_width_grid')} | {pf('half_width_interp')} | {pf('half_width_full_interp')} | {pf('rise_v')} | {pf('rise_h')} | {pf('rise_v_width')} | {pf('rise_h_width')} | {pf('crit_w_minus_1')} | {pf('slope_before')} |")
    if an.get("part3"):
        P3 = an["part3"]
        def pb(x):
            return f"{f3(x.get('b'))} +- {f3(x.get('b_se'), '{:.2g}')} ({x.get('n')} points)" if x and x.get("b") is not None else "-"
        L += ["", "## Part 3. Size fits over every row and realization", "", "### Static, one exponent over both directions and every fine-grid file (per-direction intercepts)", "", "| quantity | exponent b in N^(-b) |", "|---|---|"]
        for k, v in P3["static_pooled"].items():
            L.append(f"| {k} | {pb(v)} |")
        L.append(f"| depth_linear, Part AH's 0.02-grid files at the same shapes | {pb(P3['static_pooled_coarse_depth'])} |")
        L += ["", "### Training rows: the kink's distance below the first local chi peak as N^(-b)", "", f"- paper rows N 1000 to 4000: {pb(P3['kink_below_peak_power']['rows_N1000_4000'])}",
              f"- with the landed lower rungs N 200 and 500 (cadence 20): {pb(P3['kink_below_peak_power']['with_lower_rungs'])}", "",
              "### Training rows: size trends per decade of N (y = a + c log10 N, every paper row)", "", "| reading | N 1000 to 4000: per decade (value at N 1000) | with N 200 and 500 |", "|---|---|---|"]
        for k, v in P3["trends"].items():
            a = v["rows_N1000_4000"]; b = v.get("with_lower_rungs") or {}
            ca = f"{f3(a.get('per_decade'))} +- {f3(a.get('per_decade_se'), '{:.2g}')} ({f3(a.get('at_N1000'))})" if a.get("c", 1) is not None and a.get("per_decade") is not None else "-"
            cb = f"{f3(b.get('per_decade'))} +- {f3(b.get('per_decade_se'), '{:.2g}')}" if b and b.get("per_decade") is not None else "-"
            L.append(f"| {k} | {ca} | {cb} |")
        L += ["", "### The dense cadence's w_eff resolution at each row's first chi peak", "", "| row | updates per checkpoint | w_eff per checkpoint |", "|---|---|---|"]
        for k, v in sorted(P3["cadence_resolution_at_peak"].items()):
            L.append(f"| {k} | {v['steps_per_checkpoint']:.0f} | {v['dw_per_checkpoint']:.4f} |")
    L += ["", "## Clauses", "", "```", json.dumps(an["clauses"], indent=1, default=str), "```", ""]
    (ROOT / "tables.md").write_text("\n".join(L))


def neg_stats(g):
    """The group statistics of -x from those of x (the min and max swap)."""
    return dict(mean=-g["mean"], min=-g["max"], max=-g["min"], n=g["n"]) if g else None


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = jload(ROOT / "analysis.json"); (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    G = an["part1"]["groups"]; P = jload(ROOT / "declared.json")["predictions"]
    low = an["part1"].get("landed_lower_rungs", {})
    # figure 1: the training-row readings against N on both shapes (this task's rows, the landed lower rungs re-read with the same readers, the static
    # scans' training-free coefficients), the declared bands shaded, the predictions dotted
    low_rows = an["part1"].get("landed_lower_rows", {}).get("groups", {})
    stat = an.get("part2", {}).get("groups", {})
    fig, ax = plt.subplots(2, 3, figsize=(14, 8))
    panels = (
        ("kink minus first local chi peak (w_eff)", lambda g: g["fits_dense_sigma"]["kink_minus_peak"], lambda g: g["kink_minus_peak"], None, P["P1_kink_location"]["band_kink_minus_peak"], None, False),
        ("kink minus the onset w_eff 1", lambda g: g["fits_dense_sigma"]["kink_minus_onset"], lambda g: g["kink_minus_onset"], None, P["P1_kink_location"]["band_kink_minus_onset"], None, False),
        ("after-slope of sigma (per sigma_init per unit w_eff)", lambda g: g["fits_dense_sigma"]["slope_after_rel"], lambda g: g["slope_after_rel"], None, P["P2_after_slope"]["band_after_slope"], None, False),
        ("before-slope magnitude, cadence 20 (per sigma_init per w_eff)", lambda g: neg_stats(g["fits_20_sigma"]["slope_before_rel"]) if g.get("fits_20_sigma") else None,
         lambda g: neg_stats(g.get("slope_before_rel")), None, None, None, True),
        ("k_e: secant at e 0.2 (filled rows, open triangles static), whole row (open)", lambda g: g["k_e_secant_02"], lambda g: g["k_e_secant_02_pairs12"], "k_e_at_e02", P["P3_k_e"]["band_whole_row"], 1.98, False),
        ("k_f: whole row (filled), static at e 0.2 (triangles)", lambda g: g["k_f_whole_row"], lambda g: g.get("k_f_whole_row_modes"), "k_f_at_e02", P["P4_k_f"]["band"], 1.0, False))
    for i, (title, getter, getter_low, stat_key, band, pred_line, logy) in enumerate(panels):
        axx = ax[i // 3][i % 3]
        for direction, color, label in (("a", "C0", "hidden larger (N_v < N_h)"), ("b", "C3", "visible larger (N_v > N_h)")):
            keys = [k for k, g in G.items() if g["arm"] == "paper" and g["shape"].endswith("_" + direction)]
            Ns = [G[k]["N"] for k in keys]; vals = [getter(G[k]) for k in keys]
            m = np.array([v["mean"] if v else np.nan for v in vals]); lo_ = np.array([v["min"] if v else np.nan for v in vals]); hi_ = np.array([v["max"] if v else np.nan for v in vals])
            axx.errorbar(Ns, m, yerr=[m - lo_, hi_ - m], fmt="o", color=color, capsize=3, label=label + ", this task" if i == 0 else None)
            if i == 4:
                m2 = [G[k]["k_e_whole_row_pairs12"]["mean"] if G[k].get("k_e_whole_row_pairs12") else np.nan for k in keys]; axx.plot(Ns, m2, "o", mfc="none", color=color)
            lows = [g for g in low_rows.values() if ((g["nh"] > g["n_v"]) == (direction == "a"))]
            if lows:
                lN = [g["N"] for g in lows]; lv = [getter_low(g) for g in lows]
                lm = np.array([v["mean"] if v else np.nan for v in lv]); ll = np.array([v["min"] if v else np.nan for v in lv]); lh = np.array([v["max"] if v else np.nan for v in lv])
                axx.errorbar(lN, lm, yerr=[lm - ll, lh - lm], fmt="s", color=color, alpha=0.55, capsize=3, label=label + ", landed rows (Parts S and V) re-read" if i == 0 else None)
                if i == 4:
                    m2 = [g["k_e_whole_row_pairs12"]["mean"] if g.get("k_e_whole_row_pairs12") else np.nan for g in lows]; axx.plot(lN, m2, "s", mfc="none", color=color, alpha=0.55)
            if stat_key:
                gk = stat.get(f"fine_{'hlarge' if direction == 'a' else 'vlarge'}")
                if gk:
                    sN = [r["N"] for r in gk["rows"]]; sv = [r[stat_key]["mean"] if r.get(stat_key) else np.nan for r in gk["rows"]]
                    axx.plot(sN, sv, "^", color=color, mfc="none", ms=8, label=label + ", static scans" if i == 4 else None)
        if band is not None:
            axx.axhspan(band[0], band[1], color="0.9", zorder=0)
        if pred_line is not None:
            axx.axhline(pred_line, color="k", ls=":", lw=1)
        if logy:
            axx.set_yscale("log")
        axx.set_xscale("log"); axx.set_xlim(150, 6000); axx.set_xlabel("N = sqrt(N_v N_h)"); axx.set_title(title, fontsize=9)
    ax[0][0].legend(fontsize=7); ax[1][1].legend(fontsize=7)
    fig.suptitle("Part 1: the training-row readings against the size (shaded: the declared bands; dotted: the uniform-mode predictions)")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_ladder.png", dpi=130); plt.close(fig)
    # figure 2: the static dip against N
    if an.get("part2", {}).get("groups"):
        fig, ax = plt.subplots(1, 3, figsize=(13, 4))
        for key, g in an["part2"]["groups"].items():
            Ns = [r["N"] for r in g["rows"]]; mk = "o" if key.startswith("fine") else "s"; ls_ = "-" if key.startswith("fine") else "--"
            color = "C0" if g["direction"] == "hlarge" else "C3"
            for j, (q, title) in enumerate((("depth_linear", "dip depth below the first-order form (of Q_0)"), ("half_width_interp", "half width at half depth (w_eff, interpolated)"), ("rise_v", "visible layer's rise (of P_v)"))):
                y = [r[q]["mean"] if r[q] else np.nan for r in g["rows"]]
                ax[j].plot(Ns, y, mk, color=color, mfc=(color if key.startswith("fine") else "none"), label=f"{g['direction']}, {'0.005' if key.startswith('fine') else '0.02'} grid")
                f = g["fits"].get(q, {})
                if f.get("b") is not None:
                    xx = np.array([300, 2500]); ax[j].plot(xx, f["A"] * xx ** (-f["b"]), ls_, color=color, lw=1, alpha=0.7)
                ax[j].set_xscale("log"); ax[j].set_yscale("log"); ax[j].set_xlabel("N"); ax[j].set_title(title, fontsize=9)
        xx = np.array([300, 2500])
        ax[0].plot(xx, 6.7 * xx ** (-0.74), ":", color="k", lw=1, label="Part AH: 6.7 N^-0.74")
        for b in (0.60, 0.72):
            ax[0].plot(xx, 0.084 * (xx / 400.0) ** (-b), ":", color="0.5", lw=1, label=("declared exponent 0.60 to 0.72 (from N 400)" if b == 0.60 else None))
        for b in (0.40, 0.60):
            ax[1].plot(xx, 0.033 * (xx / 400.0) ** (-b), ":", color="0.5", lw=1, label=("declared exponent 0.40 to 0.60 (from N 400)" if b == 0.40 else None))
        ax[1].legend(fontsize=7)
        ax[0].legend(fontsize=7); fig.suptitle("Part 2: the static critical rounding against the size (lines: the power fits; dotted: the declared predictions)")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_dip.png", dpi=130); plt.close(fig)
        # the dip profiles
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for s in an["part2"]["files"]["fine"]:
            j = 0 if s["n_v"] < s["n_h"] else 1
            ax[j].plot(s["series"]["w"], s["series"]["dip_linear"], "-", lw=1, label=f"N {s['N']:.0f} s{s['seed']}")
        for s in an["part2"]["files"]["coarse"]:
            j = 0 if s["n_v"] < s["n_h"] else 1
            ax[j].plot(s["series"]["w"], s["series"]["dip_linear"], ":", lw=1, label=f"N {s['N']:.0f} s{s['seed']} (0.02 grid)")
        for j, t in enumerate(("hidden larger", "visible larger")):
            ax[j].axhline(0, color="k", lw=0.5); ax[j].set_xlabel("w_eff"); ax[j].set_ylabel("Q / Q_0 minus the first-order form"); ax[j].set_title(t); ax[j].legend(fontsize=6); ax[j].set_xlim(0.9, 1.3)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_profiles.png", dpi=130); plt.close(fig)
    # figure 3: sigma against w_eff on every row (the kink), one panel per shape
    ser = jload(ROOT / "series.json")
    shapes = sorted({(G[k]["n_v"], G[k]["nh"]) for k in G}, key=lambda t: (math.sqrt(t[0] * t[1]), t[0]))
    if shapes:
        n = len(shapes); fig, ax = plt.subplots(2, (n + 1) // 2, figsize=(4 * ((n + 1) // 2), 7), squeeze=False)
        for i, sh in enumerate(shapes):
            axx = ax[i % 2][i // 2]
            for rid, S in ser.items():
                cfg_ok = f"planted{sh[0]}_" in rid and f"_nh{sh[1]}_" in rid
                if not cfg_ok:
                    continue
                arm = "rbm_t" if "rbm_t" in rid else "paper"; pil = "pilot" in rid
                sig = np.array(S["sigma"]) / S["sigma"][0]; w = np.array(S["w1"])
                axx.plot(w, sig, "-" if arm == "paper" else "--", lw=0.8, alpha=0.5 if pil else 0.9, label=rid.replace(f"planted{sh[0]}_", "").replace(f"_nh{sh[1]}", ""))
            axx.set_title(f"({sh[0]}, {sh[1]}), N {math.sqrt(sh[0] * sh[1]):.0f}", fontsize=9); axx.set_xlabel("w_eff along u1"); axx.set_ylabel("sigma / sigma_init"); axx.legend(fontsize=5); axx.set_xlim(0.6, 1.5)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_sigma_curves.png", dpi=130); plt.close(fig)
    print("figures", sorted(p.name for p in (ROOT / "figures").glob("*.png")))


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_dissip_size_agent",
             task="clln-edges E4 (task clln-e4-rkm-dissip-size): the size and seed reach of the dissipation thread's kink and per-flip readings (N 1000 to 4000) and the static critical rounding on a 0.005 grid; CPU only, two single-thread torch lanes on logical cores 7 and 8, no GPU",
             proc_pattern="e4_rkm_dissip_size.py", updated=utcnow(), using=dict(cpu_cores=len(CORES), gpu_procs=0, gpu_note="none: CPU only by the brief, CUDA hidden"),
             granted_to_peer=dict(cpu_cores=32 - len(CORES), gpu_procs=8, note="the standing direction: the RKM experiments outrank every other job; this task holds cores 7 and 8 (coordinator's brief, 2026-10-29); the pace rules are suspended for it by the RKM priority; it stays on its two cores"),
             requests_to_peer=[], marginal_utility="moderate: the PRL-grade size reach of the dissipation thread's claims; rows costed in results/e4_rkm_dissip_size/bench.json")
    jdump(d, COORD); print("coord", COORD)


def cmd_status(a):
    jobs = job_list() if (ROOT / "queue" / "jobs.json").exists() else []
    done = [j["id"] for j in jobs if job_done(j)]; claims = ROOT / "queue" / "claims"
    live = [p.name for p in claims.glob("*") if p.is_dir() and p.name not in done and not p.name.endswith(".failed")] if claims.exists() else []
    failed = [p.name for p in claims.glob("*.failed")] if claims.exists() else []
    print(f"jobs {len(jobs)} done {len(done)} live {live} failed {failed}")


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["n1000_a", "n2000_a", "n4000_a"]); p.add_argument("--arms", nargs="+", default=["paper"]); p.add_argument("--n-upd", type=int, default=10)
    sub.add_parser("declare")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default="")
    p = sub.add_parser("pilot"); p.add_argument("--shape", required=True); p.add_argument("--steps", type=int, default=PILOT_STEPS); p.add_argument("--seed", type=int, default=0)
    sub.add_parser("schedule")
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", default="paper"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int); p.add_argument("--tag", default=""); p.add_argument("--fresh", action="store_true"); p.add_argument("--no-wait", action="store_true")
    p = sub.add_parser("static"); p.add_argument("--shapes", nargs="+", required=True); p.add_argument("--seeds", nargs="+", type=int, default=[0]); p.add_argument("--weff", nargs="*", type=float); p.add_argument("--chains", type=int, default=128); p.add_argument("--sweeps", type=int, default=300); p.add_argument("--burn", type=int, default=75)
    sub.add_parser("queue")
    p = sub.add_parser("lane"); p.add_argument("--core", type=int, required=True); p.add_argument("--skip", nargs="*")
    sub.add_parser("analyze"); sub.add_parser("figures"); sub.add_parser("status"); sub.add_parser("coord")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    try:
        globals()[f"cmd_{a.cmd}"](a)
    finally:
        restore()


if __name__ == "__main__":
    main()
