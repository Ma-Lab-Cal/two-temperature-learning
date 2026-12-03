"""Task clln-e4-rkm-dissipation: is the fall of the binarized Kirchhoff machine's dissipation per flip through learning the RULE's doing or the
ORDERING's doing, and what is the kink of the entropy production at the onset (RESEARCH_PLAN.md effort 4 Q4 / E-F 2026-10-28).
Built on the non-equilibrium scout's library (clln_edges/rkm_noneq.py: the recording chain, the entropy production per sweep with its two
halves and its linearized part, the flip count, the first-transition window) and its driver (experiments/e4_rkm_noneq.py: the Bachtis /
disorder row with the circuit's chain), whose machinery `install()` moves to this task's root; the control rows of results/e4_rkm_noneq are
read in place for Part 3.

Parts (results under results/e4_rkm_dissipation/):
  Part 1  the rules: on the planted sets at (N_v, N_h) = (400, 100), (100, 400), (200, 200) the circuit's chain evaluated along training under
          (a) paper   the contrastive rule (the control, rerun here with the task's recording: the same stream, so its sigma series equals main's rows),
          (b) hebb    the data term of the same rule alone (no negative phase): dW = 2 eta <v h>_data, the biases likewise,
          (c) rwalk   a drift of W along a FIXED random rank-one direction u_r v_r^T at a linear ramp whose endpoint matches the control's final w_eff
                      (an isotropic random walk cannot move the circuit's w_eff at all: the binarized dynamics are invariant under a global
                      conductance scaling, so inflating the Gaussian bulk leaves every gain unchanged; `rwalk_iso` runs that null once),
          (d) surr    the exact-gradient surrogate: the matched ONE-temperature RBM's likelihood at the geometric-mean temperature, i.e. the
                      ordinary +-1 RBM on W_rbm = s W (s = rkm_noneq.rbm_scale) at beta 1, trained by its own PCD-1 rule on its own logistic chain,
                      its W read back into the circuit (W = W_rbm / s) at every step, the circuit's chain evaluated on it.
          At every chi checkpoint: sigma per sweep (and its parts), the flips per sweep, sigma per flip, the magnetization along the planted
          mode (the data's mean direction u_pl) and along u1, the alignment of the two layers' fields along u_pl, the reconstruction proxy, the
          update's Frobenius step and the displacement from the init.
  Part 2  perturb: the trained control W against perturbations along random directions (and their antipodes) and along the rule's own
          directions (the data term, the negative term, the contrast), at fixed relative size, with the moment-matching error E and sigma per
          flip paired by common random numbers: the fraction of equal-error perturbations that lower sigma per flip, the slope of sigma per flip
          against E along the rule's direction.
  Part 3  kink: the two-segment fit of sigma against w_eff at the first transition against the chi peak and the onset, the slope factor, the
          second transition (chi along u2 and the covariance mode's departure), the law of the heat per sweep in m^2; on the control rows of
          main (N 200 and N 500) and new control rows at N 400 at ratios 2 and 16 (both ways).
  analyze, figures, tables; bench, declare, amend, queue, lane, coord, status, pace.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_dissipation"
ROOT = results_dir(EXP)
NONEQ_ROOT = results_dir("e4_rkm_noneq")
COORD = Path("coord/clln_edges_rkm_dissipation_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

# the shapes: the three N 200 shapes of the non-equilibrium scout (Parts 1, 2, 3) and the N 400 shapes at layer ratios 2 and 16 both ways (Part 3)
SHAPES = {"n200_a": ("planted100", 400), "n200_d": ("planted200", 200), "n200_b": ("planted400", 100),
          "n400_r2a": ("planted283", 566), "n400_r2b": ("planted566", 283), "n400_r16a": ("planted100", 1600), "n400_r16b": ("planted1600", 100)}
NEW_DATASETS = {f"planted{n}": dict(kind="planted", n_v=n, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0) for n in (283, 566, 1600)}
PART1_SHAPES = ["n200_a", "n200_d", "n200_b"]
PART3_NEW_SHAPES = ["n400_r2a", "n400_r2b", "n400_r16a", "n400_r16b"]
PART3_MAIN_SHAPES = ["n200_a", "n200_d", "n200_b", "n500_a", "n500_b"]     # read in place from results/e4_rkm_noneq (paper arm)
ARMS = ("paper", "hebb", "rwalk", "surr")
NULL_ARM = "rwalk_iso"
SEEDS = {"n200": [0, 1, 2, 3, 4], "n400": [0, 1, 2]}
SCHEDULE = {"n200": dict(steps=6000, chi_schedule=[(6000, 20)], fdr_every=10 ** 9),
            "n400": dict(steps=5000, chi_schedule=[(5000, 20)], fdr_every=10 ** 9)}
STOP_WEFF = 1.6               # hebb and rwalk rows stop at the first checkpoint whose w_eff along u1 exceeds this (the control ends at 1.24 to 1.37)
W_MAX = 8e-3                  # TwinRKM.apply's clamp (siemens), kept on every arm
_ORIG = {}


def family_of(shape):
    return shape.split("_")[0]


def install():
    """The non-equilibrium driver's machinery (and the scouts' under it) moved to this task's root, the new arms and planted sets registered."""
    if _ORIG:
        return
    NQ.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, DATASETS=dict(C.DATASETS), ARMS=dict(C.ARMS))
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT
    C.DATASETS.update(NEW_DATASETS)
    for arm in ("hebb", "rwalk", "rwalk_iso", "surr"):
        C.ARMS[arm] = dict(model="rkm", law="linear", form="binarized", rule=arm)


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    NQ.restore()


def shape_of(name):
    return SHAPES[name]


def get_rates():
    """The disorder scout's rates (0.1 x the collapse scout's sized rates): the circuit's on paper, hebb, rwalk and rwalk_iso; the RBM's on surr."""
    r = {}
    for name in C.DATASETS:
        r[name] = {arm: B.RATE_FACTOR * C.SCOUT_RATES["rbm_pcd" if arm == "surr" else "paper"] for arm in ARMS + (NULL_ARM,)}
    return r


def run_setting(dataset, nh, shape):
    S = dict(B.SETTING); S["sizes"] = {ds: [n] for ds, n in SHAPES.values()}
    sch = SCHEDULE[family_of(shape)]
    S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]; S["steps"] = S["steps_mnist"] = int(sch["steps"]); S["chi_every"] = 10 ** 9
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, nh, dataset, S)
    S["fdr_every"] = int(sch["fdr_every"]); S["eps0"] = NQ.EPS0
    return S


# ---------------------------------------------------------------------------------------------------------------------
# the control's numbers a drift row needs
# ---------------------------------------------------------------------------------------------------------------------
def control_dir(shape, seed, tag=""):
    """The finished control row of the same shape, seed and tag under this task's root (the rerun; main's rows carry no spectra.npz)."""
    ds, nh = shape_of(shape)
    d = ROOT / "runs" / C.run_id(ds, "paper", nh, seed, tag)
    if (d / "log.txt").exists() and "done" in open(d / "log.txt").read() and (d / "spectra.npz").exists():
        return d
    raise FileNotFoundError(f"no finished control row for {shape} seed {seed} tag '{tag}' under {ROOT}")


def control_final(shape, seed, tag=""):
    """The control's final w_eff along u1, its displacement ||W_T - W_0||_F, its mean per-update step ||dW||_F and its step count."""
    d = control_dir(shape, seed, tag); M, cfg = C.load_run(d); z = np.load(d / "spectra.npz")
    disp = float(np.linalg.norm(z["W_final"] - z["W_init"]))
    out = dict(dir=str(d), weff_end=float(M["weff_u1"][-1]), steps=int(M["step"][-1]), disp=disp, w0_norm=float(np.linalg.norm(z["W_init"])))
    if "dw_rms" in M and np.isfinite(M["dw_rms"]).any():
        out["dw_rms_mean"] = float(np.nanmean(M["dw_rms"])); out["dw_source"] = "metrics dw_rms"
    else:
        out["dw_rms_mean"] = disp / out["steps"]; out["dw_source"] = "displacement over steps (main's row carries no dw_rms)"
    return out


def drift_amplitude(model, u_r, v_r, w_target, c_max=2.0):
    """c by bisection so that the circuit's w_eff along the top left singular vector of W_0 + c u_r v_r^T equals w_target (u_r, v_r unit)."""
    W0 = model.W.detach().clone()
    def weff_of(c):
        W = W0 + c * u_r[:, None] * v_r[None, :]
        model.W = W
        U, S, Vt = rkm.svd_np(W.numpy())
        w = C.effective_coupling(model, U, 1, False, model.cfg.beta_paper)[0]
        model.W = W0
        return w
    lo, hi = 0.0, c_max; w_lo = weff_of(lo); w_hi = weff_of(hi)
    if w_target <= w_lo:                      # a control that has not moved (a smoke row): no drift
        return 0.0, w_lo
    assert w_target < w_hi, (w_lo, w_target, w_hi)
    for _ in range(50):
        c = 0.5 * (lo + hi)
        if weff_of(c) < w_target:
            lo = c
        else:
            hi = c
    c = 0.5 * (lo + hi)
    return c, weff_of(c)


# ---------------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------------
class Run(NQ.Run):
    """The non-equilibrium row (the circuit's recording chain at every chi checkpoint, no FDR here) with the four rules and the planted-mode,
    alignment and step observables."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None):
        super().__init__(dataset, arm, nh, seed, device, setting, rates, steps=steps, tag=tag, every=every)
        m = self.model
        self.u_pl = torch.tensor(self.modes[:, 0], dtype=torch.float64)          # the planted (centre-of-mass) mode: the data's mean direction, unit
        self.s_rbm = Q.rbm_scale(self.n_v, self.nh, setting["sigma0"], setting["beta_paper"])
        self._dw2 = 0.0; self._dw_n = 0; self.stop_weff = STOP_WEFF if arm in ("hebb", "rwalk") else None
        self.W0_t = m.W.detach().clone()
        extra = dict(rule=arm, s_rbm=self.s_rbm, stop_weff=self.stop_weff, half=self.half)
        if arm == "rwalk":
            g = torch.Generator().manual_seed(900000 + 7919 * seed + 3)
            self.u_r = (torch.where(torch.rand(self.n_v, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(self.n_v))
            self.v_r = (torch.where(torch.rand(self.nh, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(self.nh))
            ctl = control_final(self.shape_name(), seed, tag)
            c_T, w_T = drift_amplitude(m, self.u_r, self.v_r, ctl["weff_end"])
            self.c_T = c_T; self.drift_steps = int(ctl["steps"])
            extra.update(control=ctl, c_T=c_T, weff_at_c_T=w_T, step_frobenius=c_T / self.drift_steps, control_step_frobenius=ctl["dw_rms_mean"],
                         overlap_u_r_u_pl=float(abs(self.u_r @ self.u_pl)))
        if arm == "rwalk_iso":
            ctl = control_final(self.shape_name(), seed, tag)
            self.eta_iso = ctl["dw_rms_mean"]; self.g_iso = torch.Generator().manual_seed(910000 + 7919 * seed + 5)
            extra.update(control=ctl, step_frobenius=self.eta_iso)
        if arm == "surr":
            r = rkm.BinaryRBM(self.n_v, nh, 1.0, seed, dtype=torch.float64)
            r.W = self.s_rbm * m.W.detach().clone(); r.a = self.s_rbm * m.a.detach().clone(); r.b = self.s_rbm * m.b.detach().clone()
            self.rbm = r; self.x_free_rbm = (self.x_free / self.half).double()
            extra.update(rbm_sigma0_realized=float(r.W.std()), rbm_bachtis_sigma0=setting["rbm_sigma0"])
        self.config["dissipation"] = extra
        jdump(self.config, self.dir / "config.json")

    def shape_name(self):
        for k, v in SHAPES.items():
            if v == (self.dataset, self.nh):
                return k
        raise KeyError((self.dataset, self.nh))

    # ----- the rules ------------------------------------------------------------------------------------------------------
    def _record_step(self, dW):
        self._dw2 += float((dW * dW).sum()); self._dw_n += 1

    def update(self):
        m = self.model; arm = self.arm
        if arm == "paper":
            xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
            sd = m.pair_stats_from_samples(xb, yd)
            self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
            sf = m.pair_stats_from_samples(self.x_free, self.y_free)
            s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
            dW = -self.rate * s * (sd["d2"] - sf["d2"]); da = -self.rate * sa * (sd["da2"] - sf["da2"]); db = -self.rate * sb * (sd["db2"] - sf["db2"])
            self._record_step(dW); m.apply(dW, da, db); return
        if arm == "hebb":
            # the data term of the paper's rule on binary states: -eta sgn(W) <d^2>_data = -eta sgn(W) (2 half^2) + 2 eta <x y>_data; the first part
            # is the shrinkage that the free phase cancels in the contrastive rule, so the data (Hebbian) term is 2 eta <x y>_data (the biases 2 eta half <x>)
            xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
            Bn = xb.shape[0]
            dW = 2 * self.rate * (xb.T @ yd / Bn); da = 2 * self.rate * self.half * xb.mean(0); db = 2 * self.rate * self.half * yd.mean(0)
            self._record_step(dW); m.apply(dW, da, db); return
        if arm == "rwalk":
            dW = (self.c_T / self.drift_steps) * self.u_r[:, None] * self.v_r[None, :]
            self._record_step(dW); m.apply(dW, torch.zeros_like(m.a), torch.zeros_like(m.b)); return
        if arm == "rwalk_iso":
            G = torch.randn(m.W.shape, generator=self.g_iso, dtype=torch.float64)
            dW = self.eta_iso * G / G.norm()
            self._record_step(dW); m.apply(dW, torch.zeros_like(m.a), torch.zeros_like(m.b)); return
        if arm == "surr":
            r = self.rbm
            xb = (self.minibatch() / self.half).double(); dm = r.data_moments(xb)
            self.x_free_rbm, y = r.gibbs(self.x_free_rbm, self.k, self.gen)
            th = torch.tanh(self.x_free_rbm @ r.W + r.b[None])
            dWr = self.rate * (dm["xy"] - self.x_free_rbm.T @ th / self.x_free_rbm.shape[0]); dar = self.rate * (dm["x"] - self.x_free_rbm.mean(0)); dbr = self.rate * (dm["y"] - th.mean(0))
            r.apply(dWr, dar, dbr)
            W_new = (r.W / self.s_rbm).clamp(-W_MAX, W_MAX); a_new = (r.a / self.s_rbm).clamp(-W_MAX, W_MAX); b_new = (r.b / self.s_rbm).clamp(-W_MAX, W_MAX)
            self._record_step(W_new - m.W)
            m.W, m.a, m.b = W_new, a_new, b_new
            r.W, r.a, r.b = self.s_rbm * m.W, self.s_rbm * m.a, self.s_rbm * m.b          # the clamp, if it bit, written back
            return
        raise ValueError(arm)

    # ----- the observables ------------------------------------------------------------------------------------------------
    def chi_and_tau(self, U, k, V=None):
        m = self.model; S = self.setting; Bn = S["chi_chains"]; n = S["chi_sweeps"]
        ch = self.chain()
        seed = 777 + self.seed
        gen = torch.Generator().manual_seed(seed)
        idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
        v0 = (self.X[idx].double() / self.half)
        Uk = torch.tensor(U[:, :k], dtype=torch.float64); Vk = torch.tensor(V[:, :k], dtype=torch.float64)
        # the planted mode on the visible layer and its hidden image through the hidden comparators' normalized field
        W = ch.W; gh = ch.gain_h(); gv = ch.gain_v()
        f_h = (self.u_pl @ W) * gh                                     # the hidden field pattern (link-argument units) driven by u_pl
        v_img = f_h / max(float(f_h.norm()), 1e-300)
        f_v = (W @ v_img) * gv                                         # the visible field pattern driven by the hidden image
        dirs_v = torch.cat([Uk, self.u_pl[:, None]], 1); dirs_h = torch.cat([Vk, v_img[:, None]], 1)
        rec = Q.run_chain(ch, v0, n, gen, dirs_v=dirs_v, dirs_h=dirs_h)
        burn = n // 4
        out = self._moments(rec.mv[:, :, :k] / self.n_v, burn, k, self.n_v)
        out["hidden"] = self._moments(rec.mh[:, :, :k] / self.nh, burn, k, self.nh)
        ent = Q.entropy_summary(rec, burn, self.n_v + self.nh)
        extra = {f"sig_{kk}": vv for kk, vv in ent.items()}
        flips = Q.flips_per_sweep(ent, self.n_v, self.nh)
        extra.update(flips_per_sweep=flips, sig_per_flip=ent["sigma_cv"] / flips if flips > 0 else float("nan"),
                     sig_lin_per_flip=ent["sigma_lin_cv"] / flips if flips > 0 else float("nan"), heat_per_flip=ent["dE_h"] / flips if flips > 0 else float("nan"))
        # the planted mode: |m| along u_pl in spin units (1 = fully ordered along the mode), its rms, chi; the hidden image likewise
        mp = rec.mv[burn:, :, k] / math.sqrt(self.n_v); mh_ = rec.mh[burn:, :, k] / math.sqrt(self.nh)
        extra.update(m_pl=float(np.abs(mp.mean(0)).mean()), m_pl_rms=float(np.sqrt((mp ** 2).mean())), chi_pl=float((rec.mv[burn:, :, k]).var()),
                     m_pl_h=float(np.abs(mh_.mean(0)).mean()), m_pl_h_rms=float(np.sqrt((mh_ ** 2).mean())))
        u1 = Uk[:, 0]
        extra.update(overlap_u1_pl=float(abs(u1 @ self.u_pl)), overlap_v1_img=float(abs(Vk[:, 0] @ v_img)))
        # the alignment of the two layers' fields along the planted mode: the round trip u_pl -> hidden field -> visible field, its cosine with u_pl
        # (through the circuit's own per-layer normalization and through W alone), and the uniformity of the field magnitudes (1 = a clean +-1 pattern)
        extra.update(cos_round=float(f_v @ self.u_pl / max(float(f_v.norm()), 1e-300)),
                     cos_W=float(((W @ (W.T @ self.u_pl)) @ self.u_pl) / max(float((W @ (W.T @ self.u_pl)).norm()), 1e-300)),
                     unif_h=float(f_h.abs().sum() / (math.sqrt(self.nh) * max(float(f_h.norm()), 1e-300))),
                     unif_v=float(f_v.abs().sum() / (math.sqrt(self.n_v) * max(float(f_v.norm()), 1e-300))),
                     field_h_rms_arg=float(f_h.norm() / math.sqrt(self.nh)), field_v_rms_arg=float(f_v.norm() / math.sqrt(self.n_v)))
        extra.update(gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()), gain_h_cv=float(gh.std() / gh.mean()) if gh.numel() > 1 else 0.0,
                     gain_v_cv=float(gv.std() / gv.mean()) if gv.numel() > 1 else 0.0,
                     beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()),
                     M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        # the step and the displacement
        extra.update(dw_rms=math.sqrt(self._dw2 / self._dw_n) if self._dw_n else float("nan"), w_disp=float((m.W.detach() - self.W0_t).norm()),
                     w_norm=float(m.W.detach().norm()), a_norm=float(m.a.detach().norm()), b_norm=float(m.b.detach().norm()))
        self._dw2 = 0.0; self._dw_n = 0
        if self.arm == "surr":
            extra.update(weff_rbm_u1=Q.effective_coupling_rbm(self.rbm.W.numpy(), U[:, 0]))
        self._extra = extra
        return out

    def checkpoint(self, step):
        self._extra = {}; self._fdr_pending = False
        row = B.Run.checkpoint(self, step)
        row.update(self._extra)
        return row

    def train(self):
        """The Bachtis loop with the stop rule of the hebb and rwalk rows (w_eff along u1 above STOP_WEFF at a chi checkpoint ends the row)."""
        self._fdr_pending = False
        self.t0 = time.time()
        log(self.dir, f"start {self.id} N {self.N:.1f} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device} rule {self.arm}")
        r = self.checkpoint(0); log(self.dir, f"step 0 sv1 {r['sv1']:.4g} bulk99 {self.bulk['q99']:.4g} weff1 {r['weff_u1']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g} sigma {r.get('sig_sigma_per_spin', float('nan')):.4g}")
        stopped = None
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.every == 0 or step == self.steps or self.chi_due(step):
                r = self.checkpoint(step)
                if step % 1000 == 0 or step == self.steps:
                    log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} med {r['sv_median']:.4g} align {r['align_u1']:.2f} weff1 {r['weff_u1']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g} "
                                  f"sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} perflip {r.get('sig_per_flip', float('nan')):.4g} m_pl {r.get('m_pl', float('nan')):.3f} {time.time() - self.t0:.0f}s")
                    self.save()
                if self.stop_weff is not None and self.chi_due(step) and r["weff_u1"] > self.stop_weff:
                    stopped = step; break
        self.save()
        if stopped:
            log(self.dir, f"stopped at step {stopped}: weff1 {r['weff_u1']:.3g} above {self.stop_weff}")
        log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")


def make_run(shape, arm, seed, steps=None, tag="", setting=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, shape)
    return Run(ds, arm, nh, seed, "cpu", S, get_rates(), steps=steps, tag=tag, every=25)


# ---------------------------------------------------------------------------------------------------------------------
# data, bench, declare
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    rep = {}
    for name in sorted({v[0] for v in SHAPES.values()}):
        D = C.get_data(name); S = D["spins"]; ce = D["cov_eig"]
        rep[name] = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), cov_eig_top4=ce[:4].tolist(), cov_eig_median=float(np.median(ce)))
        other = NONEQ_ROOT / "data" / f"{name}.npz"
        if other.exists():
            rep[name]["equals_noneq_file"] = bool(np.array_equal(np.load(other)["spins"], S))
        print(name, json.dumps(rep[name]))
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape in a.shapes:
        ds, nh = shape_of(shape)
        for arm in a.arms:
            S = run_setting(ds, nh, shape); S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
            t = time.time(); r = Run(ds, arm, nh, 0, "cpu", S, get_rates(), steps=100, tag="bench", every=10 ** 9); t_init = time.time() - t
            r.t0 = time.time(); t = time.time()
            for _ in range(a.n_upd):
                r.update()
            t_upd = (time.time() - t) / a.n_upd
            W = r.model.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W); kk = min(K_MODES + 2, len(Sv))
            t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
            t = time.time(); r.operating_points(); t_ops = time.time() - t
            t = time.time(); rkm.svd_np(W); t_svd = time.time() - t
            sch = SCHEDULE[family_of(shape)]
            n_chi = sum(((u - (sch["chi_schedule"][i - 1][0] if i else 0)) // e) for i, (u, e) in enumerate(sch["chi_schedule"]))
            n_sv = sch["steps"] // 25
            est = (sch["steps"] * t_upd + n_chi * (t_chi + t_ops + t_svd) + n_sv * t_svd) / 3600
            row = dict(n_v=r.n_v, nh=nh, N=r.N, arm=arm, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_chi_s=t_chi, t_ops_s=t_ops, n_chi=n_chi, est_row_h=est,
                       load_at_bench=float(open("/proc/loadavg").read().split()[0]))
            out[f"{shape}_{arm}"] = row
            print(shape, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            jdump(out, ROOT / "bench.json")
    plan = {}
    for shape in PART1_SHAPES:
        for arm in ARMS:
            k = f"{shape}_{arm}"
            if k in out:
                plan[k] = out[k]["est_row_h"] * len(SEEDS["n200"])
    for shape in PART3_NEW_SHAPES:
        k = f"{shape}_paper"
        if k in out:
            plan[k] = out[k]["est_row_h"] * len(SEEDS["n400"])
    out["_plan_lane_hours"] = dict(plan, total=sum(plan.values()))
    jdump(out, ROOT / "bench.json"); print("plan lane-hours", json.dumps(out["_plan_lane_hours"]))


def cmd_declare(a):
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-dissipation",
        base="the non-equilibrium scout's declaration results/e4_rkm_noneq/declared.json (main, 1c45bb30) and under it the disorder, off-diagonal and Bachtis scouts' for every clause not restated here: the machine (paper = the binarized circuit, the two-temperature probit chain with the conductance normalization), the 0.1x sized rates, PCD-1 with minibatch 64, the planted generator (c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0), the chi chains (128 persistent chains, 300 sweeps, burn 75), the first-transition estimator (first_window / peak_first / first_local_peak), the entropy-production estimator (the control-variate form, sigma per spin), the flip count (sig_flip_h, sig_flip_v) and sigma per flip = sigma_cv / (flip_h N_h + flip_v N_v)",
        question="is the fall of the dissipation per flip through learning (results/e4_rkm_noneq/endstate.json: sigma per flip at the end 0.56 to 0.77 of the init on the off-diagonal shapes) the contrastive RULE's doing (a principle: the rule drives the steady state toward lower dissipation) or the ORDERING's doing (a consequence of ordering under any rule); and what is the kink of sigma at the onset (2026-10-28)",
        shapes={k: dict(dataset=v[0], n_v=C.DATASETS[v[0]]["n_v"], nh=v[1], N=math.sqrt(C.DATASETS[v[0]]["n_v"] * v[1]), ratio=v[1] / C.DATASETS[v[0]]["n_v"]) for k, v in SHAPES.items()},
        seeds=SEEDS, schedule=SCHEDULE, stop_weff=STOP_WEFF,
        recording="every row records at every chi checkpoint (every 20 updates): sigma per sweep and per spin with its two halves and its linearized part (the non-equilibrium scout's columns), the flip fractions per layer, the flips per sweep, sigma per flip, the linearized sigma per flip, the heat <Delta E_h> per flip, |m| along u1 (spin units through mabs_u1 sqrt N_v) and along the planted mode u_pl (the data's mean direction; m_pl, m_pl_rms, chi_pl) with the hidden image v_img = normalize(gain_h (u_pl W)) (m_pl_h), the overlaps |u1 . u_pl| and |v1 . v_img|, the alignment of the two layers' fields along u_pl: cos_round = cos(gain_v (W v_img), u_pl) (the round trip through the circuit's own per-layer normalization) and cos_W = cos(W W^T u_pl, u_pl), the field uniformities unif_h = |f_h|_1 / (sqrt N_h |f_h|_2) and unif_v, the rms link arguments along the mode, the gains and their spread, the reconstruction proxy (recon_loglik_per_spin, the circuit's comparator log-likelihood of the data after one hidden sample), the rms Frobenius step ||dW||_F over the updates since the last checkpoint (dw_rms), the displacement ||W_t - W_0||_F (w_disp) and the norms of W, a, b. No FDR on these rows (the FDR temperatures are the non-equilibrium scout's; they are not needed by Parts 1 to 3 and they doubled a row's cost).",
        part1=dict(
            shapes=PART1_SHAPES, seeds=SEEDS["n200"], arms=list(ARMS), null_arm=NULL_ARM,
            rules=dict(
                paper="the control: the paper's contrastive rule dW = -eta sgn(W) (<d^2>_data - <d^2>_free) with d_ij = x_i - s_ij y_j, which on binary states equals 2 eta (<x y>_data - <x y>_free) in volt^2 units (the shrinkage parts cancel), biases likewise; rerun here with the task's recording on the SAME streams as main's rows (the sigma series are expected to equal results/e4_rkm_noneq's rows to the printed precision; the rerun is the comparison's control)",
                hebb="the data term alone, no negative phase: dW = 2 eta <x y_d>, da = 2 eta half <x>, db = 2 eta half <y_d> (y_d the binarized data hidden state, the same eta); it orders along the data modes without matching the model's moments; the row stops at the first chi checkpoint whose w_eff along u1 exceeds 1.6 or at 6000 updates",
                rwalk="a drift of W along a FIXED random rank-one direction u_r v_r^T (unit vectors of +-1/sqrt(N) entries from the row's own stream) at a linear ramp c(t) = c_T t / T over T = the control's step count, with c_T set by bisection so that the circuit's w_eff along the top left singular vector of W_0 + c_T u_r v_r^T equals the control's FINAL w_eff (control_final: the same shape and seed), biases zero; the per-step Frobenius step c_T / T is recorded beside the control's rms step; the row stops as hebb does. Why not an isotropic random walk: the binarized circuit's dynamics are invariant under a global conductance scaling (every gain is a ratio W / M), so an isotropic walk that inflates the Gaussian bulk leaves w_eff and the chain unchanged up to the leak's share of M (g_leak 1e-4 S against M about 0.03 S, 0.3 percent); it cannot reach the control's w_eff at any step size. The null arm rwalk_iso (one seed, shape n200_b) runs that walk at the control's rms per-update step for the control's step count: predicted sigma per spin, sigma per flip and w_eff unchanged within the chains' standard errors.",
                surr="the exact-gradient surrogate: the matched one-temperature RBM at the geometric-mean temperature is the ordinary +-1 logistic RBM on W_rbm = s W, a_rbm = s a, b_rbm = s b with s = rkm_noneq.rbm_scale = sqrt(beta) / (sigma0 (N_v N_h)^(1/4)) (the two-temperature logistic RBM's (beta_h, beta_v) = ((N_h/N_v)^(1/4), (N_v/N_h)^(1/4)) have geometric mean 1), whose likelihood exists; its gradient in its PCD-1 estimate (the collapse scout's rbm_pcd update: the expected hidden state tanh on the data and on the persistent chain, the RBM's own logistic chain, the rbm_pcd sized rate 0.1 x 1.59e-4) is applied to W_rbm and read back into the circuit (W = W_rbm / s, clamped at 8e-3 S as every arm) after every update; the circuit's chain is evaluated on it. A rule that optimises a well-defined objective on a related machine, to see whether optimisation per se lowers the dissipation."),
            observables="the recording above; the comparison variable is |m| along the planted mode (m_pl) and, for rwalk, along u1 (its ordered direction is u_r, not the data's); the readings are sigma per flip at matched m (interpolated on a common m grid, 0.05 to the control's final m) against the control's, and sigma per flip against w_eff along u1",
            predictions=dict(
                ordering="if the fall is the ordering's doing: hebb and rwalk show the same per-flip fall as the control once their magnetization along their ordered mode matches the control's (sigma per flip over its init within 0.1 of the control's value at equal m, the control's end values 0.56 (400, 100), 0.73 (100, 400) and 1.8 (200, 200, a rise) from results/e4_rkm_noneq/endstate.json), and surr the same",
                rule="if the fall is the rule's doing: the control falls further than hebb and rwalk at equal m (by more than 0.1 of its init) and surr falls as the control does (optimisation lowers it) or not (the specific rule does)",
                numbers=dict(control_per_flip_end_over_init={"400_100": 0.56, "100_400": 0.73, "200_200": 1.8}, band=0.1, control_weff_end={"400_100": 1.37, "100_400": 1.24, "200_200": 1.29}),
                prior="the scout's prior (stated before any row): the per-flip fall is set by the ordered magnetization through the link arguments that the ordered mode adds to every spin (the flipping spins see larger |a| on the hotter layer), so hebb and rwalk are expected to follow the control's per-flip curve against m within the band and surr too; the diagonal's rise (the comparator's nonlinearity) is expected on every rule")),
        part2=dict(
            shapes=["n200_a", "n200_b"], seeds=SEEDS["n200"],
            protocol="on the rerun control's endpoint (W_final, a, b of the task's own paper rows): the moment-matching error E = ||<v h>_data - <v h>_model||_F / sqrt(N_v N_h) in spin units (the data moment over 2048 fixed rows with the circuit's binarized data hidden state at a fixed comparator stream, the model moment accumulated over the recording chain's 225 sweeps after burn-in, run_chain(accumulate_from=75)), with the bias errors beside it; sigma per flip from the same chain; every perturbed W' = W + eps ||W||_F D evaluated on the SAME chain seed and initial rows (paired by common random numbers); directions: 50 random Gaussian unit matrices and their antipodes at eps 0.01 and 0.03; the rule's directions D_data = <v h>_data / ||.||, D_neg = -<v h>_model / ||.||, D_rule = (<v h>_data - <v h>_model) / ||.|| at eps +-(0.005, 0.01, 0.02, 0.04, 0.08). Readings: for the random set, the fraction of perturbations with |E' - E| < 0.1 E (equal error) that lower sigma per flip (d < 0) and the fraction resolved beyond 2 paired standard errors; the antipodal pairs classed as gradient (one lowers, one raises) or curvature (both lower or both raise); along the rule's directions the slope d(sigma per flip) / dE.",
            predictions=dict(minimum="if the rule drives toward minimum dissipation: under 10 percent of the equal-error random perturbations lower sigma per flip (the antipodal pairs mostly 'both raise'), and along D_rule sigma per flip rises on both sides of eps 0 or falls with E",
                             not_minimum="if not: about 50 percent lower it (the antipodal pairs 'gradient'), and the slope along D_rule continues the training curve (sigma per flip falls as E falls, by the ordering)",
                             numbers=dict(threshold_minimum=0.10, threshold_indifferent=0.50, eps=[0.01, 0.03], n_random=50)),
            prior="the scout's prior: about 50 percent (the trained W is the rule's moment-matching fixed point up to the PCD noise, not a critical point of sigma per flip), with the antipodal pairs reading 'gradient'; along D_rule a positive slope against E (more learning, lower dissipation) that is the ordering's"),
        part3=dict(
            main_rows="the paper rows of results/e4_rkm_noneq at the shapes (400, 100), (100, 400), (200, 200) (5 seeds) and (250, 1000), (1000, 250) (3 seeds), read in place; and the rerun control rows of Part 1",
            new_rows=dict(shapes=PART3_NEW_SHAPES, seeds=SEEDS["n400"], steps=5000, chi_every=20, note="N 400 at ratios 2 and 16 both ways: (283, 566), (566, 283), (100, 1600), (1600, 100)"),
            measures="per row: (i) the first transition: the two-segment fit of sigma per spin against w_eff along u1 from the window's first point to 1.5x past the first local chi peak (the non-equilibrium scout's sigma_window_fit), its breakpoint against the first local chi peak's w_eff and against the onset w_eff 1, the slope factor slope_after / slope_before, its z; the same fit on the linearized part and on the per-flip sigma; (ii) the second transition: chi along u2 after the first peak, the covariance mode 1's departure step (base.departures), the two-segment fit of sigma against w_eff along u2 from the first chi peak's step to the end, the breakpoint against the chi_u2 peak's w_eff; (iii) the law in m^2: sigma_lin / sigma_lin(init) and the heat <Delta E_h> / its init against m_1^2 + m_2^2 (m_k = mabs_uk sqrt N_v, the ordered magnetizations along the first two singular directions), the linear fit's slope k and residual, k per shape and ratio; the per-flip sigma against the same",
            framing="the kink's existence at a mean-field onset is known (Crochik and Tome; Noa et al.; the literature block); the measured claims are about the learning control parameter (where the kink sits on the trained coupling's path against the chi peak and the onset), the slope factor's dependence on the layer ratio, the repetition at the second feature's onset and the law in m^2",
            predictions=dict(kink_location="the kink sits 0.04 to 0.08 below the first local chi peak in w_eff at every ratio (main's rows: 1.04 to 1.05 against 1.10 to 1.12 at N 200) and just above the onset (1.0)",
                             slope_factor="the slope factor grows with the layer ratio (the two-temperature part grows with (rho + 1/rho - 2)); on the diagonal the kink is a rise (the comparator's nonlinearity)",
                             second_kink="a second kink appears at the second mode's onset (the chi_u2 peak) with the same law in m^2 (the slope k of sigma_lin against m_1^2 + m_2^2 unchanged across the two transitions within 20 percent)",
                             m2_law="sigma_lin / sigma_lin(0) = 1 - k (m_1^2 + m_2^2) with k between 1 and 2 and the same k within 30 percent across ratios 2 to 16 (the mode's contribution to the heat is the ordered fraction of the flipping spins' arguments)")),
        part4="the reading: principle or consequence from Part 1's matched-m comparison and Part 2's fraction; the kink from Part 3's law in m^2; the detector question from the kink's size against the chains' resolution (the slope change's z and the per-checkpoint standard error)",
        literature=dict(
            source="coordinator message 001 (2026-10-28T04:30Z) and the literature scout's report data/clln-e4-fss-lit/report.md sections 5.5, 6 (row L9) and recommendation 6, notes.md L8a, L9b, read before this declaration",
            kink="an entropy-production kink at a mean-field continuous transition is a KNOWN signature (Crochik and Tome 2005: 'a discontinuity in the first derivative' in mean field; Noa et al. 2019; Martynec, Klapp and Loos 2020 on two-temperature lattices): Part 3 is framed as what is new here, the LEARNING as the control parameter (the effective coupling grown by training crosses the onset) and the repetition per feature (a kink at every mode's onset, the second transition), not the existence of the kink",
            baiesi_rosso="Baiesi and Rosso 2025 (arXiv 2512.11415) train a non-reversible bipartite generative chain with two independent conditionals by a likelihood gradient and find that training never selects the reversible limit and that low KL comes only at LARGE entropy production, the opposite sign to the circuit's per-flip fall under the contrastive rule (their sigma the latent chain's cycle current, ours the two-temperature heat flow). Rule (d), the surrogate likelihood gradient on the two-temperature chain, is the direct comparison and its prediction is declared in both directions: (i) if the per-flip fall is the ordering's, surr falls as the control does at equal m (within the 0.1 band) and the sign difference with Baiesi and Rosso is a property of their unconstrained non-reciprocity (w and w-bar independent) against the two-temperature constraint w-bar = (beta_v / beta_h) w^T, under which an ordered mode pins the spins of both layers and lowers the heat per flip; (ii) if the likelihood gradient raises sigma per flip while the contrastive rule lowers it at equal m (surr above the control by more than 0.1 of the init), the direction of the dissipation is set by the rule and Baiesi and Rosso's statement transfers to the constrained chain; a third outcome, surr falling less than the control but not rising, is read as 'the rule matters but the sign is the constraint's'. The scout's prior is (i).",
            questions="posted for the literature scout in data/clln-e4-rkm-dissipation/notes.md (QUESTIONS FOR LITERATURE)"),
        compute=dict(lanes="CPU only, single-thread torch (OMP and torch threads 1) on logical cores 12, 13, 14, 4, 6, 7, 8 from 08:00Z (before that one lane on core 12 for bench and smoke); no GPU process; no pace rule (the replica's pace logged every 30 min read-only into pace_log.txt)",
                     budget="about one day; costs per row in bench.json", order=["bench and smoke", "Part 1 control rows (n200, 5 seeds)", "Part 1 hebb, rwalk, surr rows and the null", "Part 3 new rows at ratio 16 then ratio 2", "Part 2 perturbations (after the control rows)", "analysis, figures, report"],
                     cut_order=["Part 3's ratio 16 rows", "Part 1's rule surr", "Part 1's seeds 3 and 4"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# rows, queue
# ---------------------------------------------------------------------------------------------------------------------
def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """The rows in the declared order, one line each: `run SHAPE ARM SEED`; the control rows first (the drift rows read them)."""
    rows = []
    for s in SEEDS["n200"]:
        for shape in PART1_SHAPES:
            rows.append(f"run {shape} paper {s}")
    for s in SEEDS["n400"]:
        for shape in PART3_NEW_SHAPES:
            rows.append(f"run {shape} paper {s}")
    for s in SEEDS["n200"]:
        for shape in PART1_SHAPES:
            for arm in ("hebb", "rwalk", "surr"):
                rows.append(f"run {shape} {arm} {s}")
    rows.append(f"run n200_b {NULL_ARM} 0")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the perturbations
# ---------------------------------------------------------------------------------------------------------------------
PERTURB_EPS_RANDOM = [0.01, 0.03, 0.1]          # 0.1 added by amendment 2 (resolution)
PERTURB_EPS_RULE = [0.005, 0.01, 0.02, 0.04, 0.08]
PERTURB_N_RANDOM = 50
PERTURB_DATA_ROWS = 2048


def chain_reading(model, v0, seed, sweeps=300, burn=75):
    """sigma, flips, sigma per flip (per chain, for pairing) and the model moments of the circuit's chain on the model as it stands."""
    ch = Q.chain_of(model)
    gen = torch.Generator().manual_seed(seed)
    rec = Q.run_chain(ch, v0, sweeps, gen, accumulate_from=burn)
    n_v, n_h = model.W.shape
    sig_c = (rec.sig_h + rec.sig_v)[burn:].mean(0)                               # per chain (B,)
    fl_c = (rec.flip_h[burn:].mean(0) * n_h + rec.flip_v[burn:].mean(0) * n_v)
    ent = Q.entropy_summary(rec, burn, n_v + n_h)
    return dict(sigma_c=sig_c, flips_c=fl_c, per_flip_c=sig_c / np.where(fl_c > 0, fl_c, np.nan), ent=ent, vh=rec.vh, v_mean=rec.v_mean, h_mean=rec.h_mean)


def moment_error(model, X_spins, gen_seed, vh_model, v_mean, h_mean):
    """E over the pairs (spin units, rms per pair) and over the biases: the data moments with the circuit's binarized data hidden state."""
    gen = torch.Generator().manual_seed(gen_seed)
    x = X_spins * model.half
    yd = model.data_hidden(x, gen) / model.half
    xd = X_spins
    M_d = xd.T @ yd / xd.shape[0]
    n_v, n_h = M_d.shape
    R = M_d - vh_model
    return dict(E=float(R.norm() / math.sqrt(n_v * n_h)), E_a=float((xd.mean(0) - v_mean).norm() / math.sqrt(n_v)), E_b=float((yd.mean(0) - h_mean).norm() / math.sqrt(n_h)),
                M_d=M_d, R=R)


def perturb_rows():
    """The perturbation records, one file per (shape, seed) under perturb/ (several lanes write at once: a shared file lost rows to the last writer)."""
    return {p.stem: jload(p) for p in sorted((ROOT / "perturb").glob("*.json"))}


def cmd_perturb(a):
    (ROOT / "perturb").mkdir(parents=True, exist_ok=True)
    for shape in a.shapes:
        ds, nh = shape_of(shape)
        for seed in a.seeds:
            key = f"{shape}_s{seed}"
            if (ROOT / "perturb" / f"{key}.json").exists() and not a.fresh:
                print("exists", key); continue
            d = ROOT / "runs" / C.run_id(ds, "paper", nh, seed)
            if not ((d / "log.txt").exists() and "done" in open(d / "log.txt").read()):
                print("control row not finished", d); continue
            t0 = time.time()
            z = np.load(d / "spectra.npz"); cfg = jload(d / "config.json")
            S = dict(cfg["setting"]); m = C.make_rkm(cfg["n_v"], nh, seed, "cpu", S)
            m.W = torch.tensor(z["W_final"], dtype=torch.float64); m.a = torch.tensor(z["a"], dtype=torch.float64); m.b = torch.tensor(z["b"], dtype=torch.float64)
            n_v = cfg["n_v"]; W_ref = m.W.clone(); wnorm = float(W_ref.norm())
            D = C.get_data(ds); rng = np.random.default_rng(12345 + seed)
            X_spins = torch.tensor(D["spins"][rng.choice(D["spins"].shape[0], PERTURB_DATA_ROWS, replace=False)], dtype=torch.float64)
            v0 = torch.tensor(D["spins"][rng.choice(D["spins"].shape[0], S["chi_chains"], replace=True)], dtype=torch.float64)
            cseed = 777 + seed
            ref = chain_reading(m, v0, cseed); me = moment_error(m, X_spins, 31 + seed, ref["vh"], ref["v_mean"], ref["h_mean"])
            pf0 = float(np.nanmean(ref["per_flip_c"]))
            rec = dict(shape=shape, seed=seed, n_v=n_v, nh=nh, w_norm=wnorm, E=me["E"], E_a=me["E_a"], E_b=me["E_b"], sigma_per_spin=ref["ent"]["sigma_per_spin"],
                       per_flip=pf0, flips=float(ref["flips_c"].mean()), weff_u1=float(C.effective_coupling(m, rkm.svd_np(m.W.numpy())[0], 1, False, S["beta_paper"])[0]),
                       random=[], rule={})
            # the rule's directions (unit Frobenius)
            dirs = {"data": me["M_d"] / me["M_d"].norm(), "neg": -ref["vh"] / ref["vh"].norm(), "rule": me["R"] / me["R"].norm()}
            rec["rule_dir_cosines"] = dict(data_neg=float((dirs["data"] * dirs["neg"]).sum()), data_rule=float((dirs["data"] * dirs["rule"]).sum()), neg_rule=float((dirs["neg"] * dirs["rule"]).sum()))

            def evaluate(Dm, eps):
                m.W = W_ref + eps * wnorm * Dm
                r = chain_reading(m, v0, cseed); e = moment_error(m, X_spins, 31 + seed, r["vh"], r["v_mean"], r["h_mean"])
                m.W = W_ref.clone()
                dpf = r["per_flip_c"] - ref["per_flip_c"]; ok = np.isfinite(dpf)
                U1 = rkm.svd_np((W_ref + eps * wnorm * Dm).numpy())[0]
                m.W = W_ref + eps * wnorm * Dm; w1 = float(C.effective_coupling(m, U1, 1, False, S["beta_paper"])[0]); m.W = W_ref.clone()
                return dict(eps=eps, E=e["E"], dE=e["E"] - me["E"], per_flip=float(np.nanmean(r["per_flip_c"])), d_per_flip=float(dpf[ok].mean()),
                            d_per_flip_se=float(dpf[ok].std(ddof=1) / math.sqrt(ok.sum())), d_sigma=float(r["ent"]["sigma_per_spin"] - ref["ent"]["sigma_per_spin"]),
                            d_flips=float(r["flips_c"].mean() - ref["flips_c"].mean()), weff_u1=w1)
            g = torch.Generator().manual_seed(4242 + seed)
            for i in range(PERTURB_N_RANDOM):
                G = torch.randn(W_ref.shape, generator=g, dtype=torch.float64); G = G / G.norm()
                for eps in PERTURB_EPS_RANDOM:
                    rp = evaluate(G, eps); rm = evaluate(-G, eps)
                    rec["random"].append(dict(i=i, eps=eps, plus=rp, minus=rm))
                if i % 10 == 0:
                    print(key, f"random {i} eps {PERTURB_EPS_RANDOM[0]}: d_pf {rp['d_per_flip']:+.3e} +- {rp['d_per_flip_se']:.1e} (antipode {rm['d_per_flip']:+.3e}) dE {rp['dE']:+.2e} / E {me['E']:.3e} {time.time() - t0:.0f}s", flush=True)
            for name, Dm in dirs.items():
                rec["rule"][name] = []
                for eps in PERTURB_EPS_RULE:
                    for sgn in (1.0, -1.0):
                        rec["rule"][name].append(evaluate(Dm, sgn * eps))          # W + (sgn eps) ||W|| D: the two sides of the direction
                print(key, name, " ".join(f"{r['eps']:+.3f}: dpf {r['d_per_flip']:+.2e} dE {r['dE']:+.2e}" for r in rec["rule"][name]), flush=True)
            rec["seconds"] = time.time() - t0
            jdump(rec, ROOT / "perturb" / f"{key}.json")
            print(key, f"done {rec['seconds']:.0f}s E {me['E']:.3e} per_flip {pf0:.4e} weff {rec['weff_u1']:.3f}", flush=True)


def perturb_summary():
    P = perturb_rows()
    if not P:
        return {}
    out = {}
    for key, rec in P.items():
        s = dict(shape=rec["shape"], seed=rec["seed"], E=rec["E"], per_flip=rec["per_flip"], weff_u1=rec["weff_u1"], random={}, rule={}, cosines=rec["rule_dir_cosines"])
        for eps in PERTURB_EPS_RANDOM:
            rows = [r for r in rec["random"] if r["eps"] == eps]
            if not rows:
                continue
            both = [(r["plus"], r["minus"]) for r in rows]
            flat = [x for pm in both for x in pm]
            equal = [x for x in flat if abs(x["dE"]) < 0.1 * rec["E"]]
            lower = [x for x in equal if x["d_per_flip"] < 0]
            resolved = [x for x in equal if abs(x["d_per_flip"]) > 2 * x["d_per_flip_se"]]
            lower_res = [x for x in resolved if x["d_per_flip"] < 0]
            cls = {"gradient": 0, "both_lower": 0, "both_raise": 0}
            for p, q in both:
                if p["d_per_flip"] < 0 and q["d_per_flip"] < 0:
                    cls["both_lower"] += 1
                elif p["d_per_flip"] > 0 and q["d_per_flip"] > 0:
                    cls["both_raise"] += 1
                else:
                    cls["gradient"] += 1
            s["random"][f"{eps:g}"] = dict(n=len(flat), n_equal_error=len(equal), frac_lower=len(lower) / max(len(equal), 1), n_resolved=len(resolved),
                                           frac_lower_resolved=len(lower_res) / max(len(resolved), 1), pairs=cls,
                                           mean_d_per_flip=float(np.mean([x["d_per_flip"] for x in flat])), mean_abs_d_per_flip=float(np.mean([abs(x["d_per_flip"]) for x in flat])),
                                           mean_se=float(np.mean([x["d_per_flip_se"] for x in flat])), mean_abs_dE_over_E=float(np.mean([abs(x["dE"]) for x in flat]) / rec["E"]),
                                           mean_d_weff=float(np.mean([x["weff_u1"] - rec["weff_u1"] for x in flat])),
                                           mean_curvature=float(np.mean([p["d_per_flip"] + q["d_per_flip"] for p, q in both])))
        pts = [(x["weff_u1"] - rec["weff_u1"], x["d_per_flip"] / rec["per_flip"]) for r in rec["random"] for x in (r["plus"], r["minus"])] + \
              [(x["weff_u1"] - rec["weff_u1"], x["d_per_flip"] / rec["per_flip"]) for rows in rec["rule"].values() for x in rows]
        X = np.array([p[0] for p in pts]); Y = np.array([p[1] for p in pts]); A = np.vstack([X, np.ones_like(X)]).T; cc, *_ = np.linalg.lstsq(A, Y, rcond=None)
        s["collapse"] = dict(slope_dpf_rel_per_dweff=float(cc[0]), intercept=float(cc[1]), corr=float(np.corrcoef(X, Y)[0, 1]), n=int(X.size),
                             rms_resid=float(np.sqrt(np.mean((A @ cc - Y) ** 2))), rms_y=float(np.sqrt(np.mean(Y ** 2))))
        for name, rows in rec["rule"].items():
            x = np.array([r["dE"] for r in rows]); y = np.array([r["d_per_flip"] for r in rows]); e = np.array([r["eps"] for r in rows])
            A = np.vstack([x, np.ones_like(x)]).T; cc, *_ = np.linalg.lstsq(A, y, rcond=None)
            small = np.abs(e) <= 0.02
            A2 = np.vstack([e[small], np.ones(small.sum())]).T; c2, *_ = np.linalg.lstsq(A2, y[small], rcond=None)
            s["rule"][name] = dict(slope_dpf_dE=float(cc[0]), slope_dpf_deps_small=float(c2[0]), slope_dE_deps=float(np.polyfit(e[small], x[small], 1)[0]),
                                   points=[dict(eps=r["eps"], dE=r["dE"], d_per_flip=r["d_per_flip"], d_per_flip_se=r["d_per_flip_se"], d_weff=r["weff_u1"] - rec["weff_u1"]) for r in rows])
        out[key] = s
    # per shape
    shapes = {}
    for key, s in out.items():
        g = shapes.setdefault(s["shape"], dict(seeds=[], frac_lower={f"{e:g}": [] for e in PERTURB_EPS_RANDOM}, frac_lower_resolved={f"{e:g}": [] for e in PERTURB_EPS_RANDOM},
                                                gradient_frac={f"{e:g}": [] for e in PERTURB_EPS_RANDOM}, both_raise_frac={f"{e:g}": [] for e in PERTURB_EPS_RANDOM},
                                                mean_curvature_rel={f"{e:g}": [] for e in PERTURB_EPS_RANDOM}, slope_rule=[], slope_data=[], slope_neg=[], E=[], per_flip=[]))
        g["seeds"].append(s["seed"]); g["E"].append(s["E"]); g["per_flip"].append(s["per_flip"])
        for e in PERTURB_EPS_RANDOM:
            if f"{e:g}" not in s["random"]:
                continue
            r = s["random"][f"{e:g}"]; g["frac_lower"][f"{e:g}"].append(r["frac_lower"]); g["frac_lower_resolved"][f"{e:g}"].append(r["frac_lower_resolved"])
            g["gradient_frac"][f"{e:g}"].append(r["pairs"]["gradient"] / max(sum(r["pairs"].values()), 1)); g["both_raise_frac"][f"{e:g}"].append(r["pairs"]["both_raise"] / max(sum(r["pairs"].values()), 1))
            g["mean_curvature_rel"][f"{e:g}"].append(r["mean_curvature"] / s["per_flip"])
        g["slope_rule"].append(s["rule"]["rule"]["slope_dpf_dE"]); g["slope_data"].append(s["rule"]["data"]["slope_dpf_dE"]); g["slope_neg"].append(s["rule"]["neg"]["slope_dpf_dE"])
        g.setdefault("collapse_slope", []).append(s["collapse"]["slope_dpf_rel_per_dweff"]); g.setdefault("collapse_corr", []).append(s["collapse"]["corr"])
        g.setdefault("collapse_resid_over_rms", []).append(s["collapse"]["rms_resid"] / s["collapse"]["rms_y"])
    for sh, g in shapes.items():
        for k in ("slope_rule", "slope_data", "slope_neg", "E", "per_flip", "collapse_slope", "collapse_corr", "collapse_resid_over_rms"):
            g[k] = NQ.gstats(g[k])
        for e in PERTURB_EPS_RANDOM:
            for k in ("frac_lower", "frac_lower_resolved", "gradient_frac", "both_raise_frac", "mean_curvature_rel"):
                g[k][f"{e:g}"] = NQ.gstats(g[k][f"{e:g}"])
    return dict(rows=out, shapes=shapes)


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def finished_rows(root=None):
    root = root or ROOT
    out = []
    for p in sorted((root / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out.append(d)
    return out


def series_of(d):
    """The per-checkpoint series of a row (chi checkpoints only): w_eff along u1 and u2, chi along u1 and u2, sigma (per spin, lin, nl, per flip), flips,
    m along u1, u2 and the planted mode, the heat, the alignment columns, the step and the displacement."""
    M, cfg = C.load_run(d)
    fin = np.isfinite(M["chi_u1"])
    n = cfg["n_v"] + cfg["nh"]
    S = dict(step=M["step"][fin], w1=M["weff_u1"][fin], w2=M["weff_u2"][fin], chi1=M["chi_u1"][fin] * cfg["n_v"], chi2=M["chi_u2"][fin] * cfg["n_v"],
             sigma=M["sig_sigma_per_spin"][fin], sigma_se=M["sig_sigma_per_spin_se"][fin], lin=M["sig_sigma_lin_cv"][fin] / n, nl=M["sig_sigma_nl_cv"][fin] / n,
             dEh=M["sig_dE_h"][fin], m1=M["mabs_u1"][fin] * math.sqrt(cfg["n_v"]), m2=M["mabs_u2"][fin] * math.sqrt(cfg["n_v"]),
             m1h=M["mabsh_u1"][fin] * math.sqrt(cfg["nh"]) if "mabsh_u1" in M else None, m2h=M["mabsh_u2"][fin] * math.sqrt(cfg["nh"]) if "mabsh_u2" in M else None,
             recon=M["recon_loglik_per_spin"][fin] if "recon_loglik_per_spin" in M else None,
             mode1_sv=M["mode1_sv"][fin], mode0_align=M["mode0_align"][fin], mode1_align=M["mode1_align"][fin])
    if "sig_flip_h" in M:
        S["flips"] = M["sig_flip_h"][fin] * cfg["nh"] + M["sig_flip_v"][fin] * cfg["n_v"]
        S["per_flip"] = S["sigma"] * n / np.where(S["flips"] > 0, S["flips"], np.nan)
        S["lin_per_flip"] = S["lin"] * n / np.where(S["flips"] > 0, S["flips"], np.nan)
    for k in ("m_pl", "m_pl_rms", "m_pl_h", "cos_round", "cos_W", "unif_h", "unif_v", "overlap_u1_pl", "dw_rms", "w_disp", "heat_per_flip", "field_h_rms_arg", "field_v_rms_arg", "chi_pl"):
        if k in M:
            S[k] = M[k][fin]
    return S, M, cfg


def interp_on_grid(x, y, grid):
    """y against the monotone-ised x (the running maximum of x) on grid, nan outside the range."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    x = x[ok]; y = y[ok]
    if x.size < 3:
        return np.full(len(grid), np.nan)
    xm = np.maximum.accumulate(x)
    out = np.interp(grid, xm, y, left=np.nan, right=np.nan)
    out[(grid < xm[0]) | (grid > xm[-1])] = np.nan
    return out


M_GRID = np.round(np.arange(0.05, 0.96, 0.05), 3)
W_GRID = np.round(np.arange(0.65, 1.61, 0.05), 3)


def part1_summary():
    """Per shape and arm: sigma per flip over its init against the ordered magnetization (m along the planted mode for paper, hebb, surr; along u1
    for rwalk) and against w_eff along u1, interpolated on common grids and averaged over seeds; the matched-m differences to the control."""
    rows = {}
    for d in finished_rows():
        S, M, cfg = series_of(d)
        if "per_flip" not in S:
            continue
        shape = [k for k, v in SHAPES.items() if v == (cfg["dataset"], cfg["nh"])]
        if not shape or shape[0] not in PART1_SHAPES:
            continue
        arm = cfg["arm"]
        m_ord = S["m1"] if arm in ("rwalk", "rwalk_iso") else S["m_pl"]
        pf0 = S["per_flip"][0]; s0 = S["sigma"][0]; l0 = S["lin_per_flip"][0]; f0 = S["flips"][0]
        rec = dict(id=d.name, shape=shape[0], arm=arm, seed=cfg["seed"], steps=int(S["step"][-1]), per_flip_init=float(pf0), sigma_init=float(s0),
                   per_flip_end=float(S["per_flip"][-1]), per_flip_end_over_init=float(S["per_flip"][-1] / pf0), sigma_end_over_init=float(S["sigma"][-1] / s0),
                   flips_end_over_init=float(S["flips"][-1] / f0), m_end=float(m_ord[-1]), m_pl_end=float(S["m_pl"][-1]), m1_end=float(S["m1"][-1]), w_end=float(S["w1"][-1]),
                   cos_round_end=float(S["cos_round"][-1]), cos_round_init=float(S["cos_round"][0]), overlap_u1_pl_end=float(S["overlap_u1_pl"][-1]),
                   recon_init=float(S["recon"][0]), recon_end=float(S["recon"][-1]), dw_rms_mean=float(np.nanmean(S["dw_rms"][1:])), w_disp_end=float(S["w_disp"][-1]),
                   pf_vs_m=interp_on_grid(m_ord, S["per_flip"] / pf0, M_GRID).tolist(), lpf_vs_m=interp_on_grid(m_ord, S["lin_per_flip"] / l0, M_GRID).tolist(),
                   sigma_vs_m=interp_on_grid(m_ord, S["sigma"] / s0, M_GRID).tolist(), flips_vs_m=interp_on_grid(m_ord, S["flips"] / f0, M_GRID).tolist(),
                   pf_vs_w=interp_on_grid(S["w1"], S["per_flip"] / pf0, W_GRID).tolist(), m_vs_w=interp_on_grid(S["w1"], m_ord, W_GRID).tolist(),
                   _series=dict(step=S["step"].tolist(), m=m_ord.tolist(), m_pl=S["m_pl"].tolist(), m1=S["m1"].tolist(), w1=S["w1"].tolist(), per_flip=(S["per_flip"] / pf0).tolist(),
                                sigma=(S["sigma"] / s0).tolist(), flips=(S["flips"] / f0).tolist(), lin_per_flip=(S["lin_per_flip"] / l0).tolist(), cos_round=S["cos_round"].tolist(),
                                recon=S["recon"].tolist(), heat_per_flip=S["heat_per_flip"].tolist(), chi1=S["chi1"].tolist()))
        rows[d.name] = rec
    groups = {}
    for r in rows.values():
        groups.setdefault(f"{r['shape']}_{r['arm']}", []).append(r)
    summ = {}
    for key, rs in groups.items():
        shape, arm = rs[0]["shape"], rs[0]["arm"]
        g = dict(shape=shape, arm=arm, n=len(rs), seeds=[r["seed"] for r in rs])
        for q in ("per_flip_end_over_init", "sigma_end_over_init", "flips_end_over_init", "m_end", "m_pl_end", "w_end", "cos_round_end", "recon_end", "dw_rms_mean", "w_disp_end", "overlap_u1_pl_end"):
            g[q] = NQ.gstats([r[q] for r in rs])
        for q in ("pf_vs_m", "lpf_vs_m", "sigma_vs_m", "flips_vs_m", "pf_vs_w", "m_vs_w"):
            A = np.array([r[q] for r in rs], dtype=float)
            with np.errstate(all="ignore"):
                g[q] = dict(mean=np.nanmean(A, 0).tolist(), sd=np.nanstd(A, 0).tolist(), n=np.isfinite(A).sum(0).tolist())
        summ[key] = g
    # matched-m comparison to the control per shape
    comp = {}
    for shape in PART1_SHAPES:
        ctl = summ.get(f"{shape}_paper")
        if not ctl:
            continue
        c = np.array(ctl["pf_vs_m"]["mean"]); comp[shape] = dict(control_pf_vs_m=c.tolist(), m_grid=M_GRID.tolist(), arms={})
        for arm in ("hebb", "rwalk", "surr", NULL_ARM):
            g = summ.get(f"{shape}_{arm}")
            if not g:
                continue
            x = np.array(g["pf_vs_m"]["mean"]); diff = x - c
            ok = np.isfinite(diff)
            comp[shape]["arms"][arm] = dict(diff_vs_m=diff.tolist(), n_matched=int(ok.sum()), max_abs_diff=float(np.nanmax(np.abs(diff))) if ok.any() else None,
                                           mean_diff=float(np.nanmean(diff)) if ok.any() else None, within_band=bool(np.nanmax(np.abs(diff)) < 0.1) if ok.any() else None,
                                           diff_at_control_end=None)
            # at the control's final m (the nearest grid point at or below it)
            m_end = ctl["m_end"]["mean"]; j = int(np.searchsorted(M_GRID, m_end, side="right") - 1)
            while j >= 0 and not (np.isfinite(x[j]) and np.isfinite(c[j])):
                j -= 1
            if j >= 0:
                comp[shape]["arms"][arm]["diff_at_control_end"] = dict(m=float(M_GRID[j]), control=float(c[j]), arm=float(x[j]), diff=float(x[j] - c[j]))
    return dict(rows={k: {kk: vv for kk, vv in r.items() if kk != "_series"} for k, r in rows.items()}, groups=summ, comparison=comp,
                series={k: r["_series"] for k, r in rows.items()})


def kink_of_row(d):
    """Part 3's measures on one control row (any root): the non-equilibrium scout's row summary (first transition) plus the second transition and the m^2 law."""
    rs = NQ.row_summary(d)
    S, M, cfg = series_of(d)
    out = dict(id=d.name, root=str(d.parent.parent), n_v=cfg["n_v"], nh=cfg["nh"], ratio=cfg["nh"] / cfg["n_v"], seed=cfg["seed"], N=cfg["N"], steps=int(S["step"][-1]),
               first=dict(fit_sigma=rs.get("sigma_window_fit"), chi_peak_w=(rs.get("first_peak") or {}).get("w"), chi_peak_step=(rs.get("first_peak") or {}).get("step"),
                          bachtis_peak_w=rs.get("chi_peak_w"), window=rs.get("window"), sigma_init=rs["sigma_init"]["sigma"], sigma_at_first_peak=(rs.get("first_peak") or {}).get("sigma")),
               departures=rs["departures"])
    f = out["first"]["fit_sigma"]
    if f:
        out["first"]["slope_factor"] = f["slope_after"] / f["slope_before"] if f["slope_before"] != 0 else None
        s0 = out["first"]["sigma_init"]
        out["first"]["slope_after_rel"] = f["slope_after"] / s0 if s0 else None; out["first"]["slope_before_rel"] = f["slope_before"] / s0 if s0 else None
        out["first"]["kink_minus_peak"] = (f["breakpoint"] - out["first"]["chi_peak_w"]) if out["first"]["chi_peak_w"] else None
        out["first"]["kink_minus_onset"] = f["breakpoint"] - 1.0
    # the same fit on the linearized part and on the per-flip sigma over the same range
    if rs.get("window") and out["first"]["chi_peak_step"]:
        st = S["step"]; a0 = int(np.searchsorted(st, rs["window"][0])); a1 = int(np.searchsorted(st, out["first"]["chi_peak_step"])); a2 = min(st.size - 1, a1 + max((a1 - a0) // 2, 5))
        sel = slice(a0, a2 + 1)
        out["first"]["fit_lin"] = NQ.two_segment_fit(S["w1"][sel], S["lin"][sel])
        if "per_flip" in S:
            out["first"]["fit_per_flip"] = NQ.two_segment_fit(S["w1"][sel], S["per_flip"][sel])
            out["first"]["fit_flips"] = NQ.two_segment_fit(S["w1"][sel], S["flips"][sel])
        for k in ("fit_lin", "fit_per_flip", "fit_flips"):
            ff = out["first"].get(k)
            if ff:
                ff["slope_factor"] = ff["slope_after"] / ff["slope_before"] if ff["slope_before"] != 0 else None; ff["kink_minus_peak"] = ff["breakpoint"] - out["first"]["chi_peak_w"]
    # the second transition: chi along u2 after the first peak, the covariance mode 1's departure
    sec = dict(departure_mode1=rs["departures"].get("1"))
    if out["first"]["chi_peak_step"]:
        st = S["step"]; i1 = int(np.searchsorted(st, out["first"]["chi_peak_step"]))
        if st.size - i1 > 12:
            w2 = S["w2"][i1:]; chi2 = S["chi2"][i1:]; sg = S["sigma"][i1:]; stp = st[i1:]
            k = np.convolve(chi2, np.ones(3) / 3.0, mode="same"); j = int(np.nanargmax(k))
            sec.update(chi2_peak_w=float(w2[j]), chi2_peak_step=int(stp[j]), chi2_peak=float(chi2[j]), chi2_at_first_peak=float(chi2[0]), w2_at_first_peak=float(w2[0]), w2_end=float(w2[-1]),
                       peak_at_end=bool(j >= stp.size - 3))
            jj = min(stp.size - 1, j + max((j) // 2, 5))
            sec["fit_sigma"] = NQ.two_segment_fit(w2[: jj + 1], sg[: jj + 1])
            sec["fit_lin"] = NQ.two_segment_fit(w2[: jj + 1], S["lin"][i1: i1 + jj + 1])
            if "per_flip" in S:
                sec["fit_per_flip"] = NQ.two_segment_fit(w2[: jj + 1], S["per_flip"][i1: i1 + jj + 1])
            for kname in ("fit_sigma", "fit_lin", "fit_per_flip"):
                ff = sec.get(kname)
                if ff:
                    ff["slope_factor"] = ff["slope_after"] / ff["slope_before"] if ff["slope_before"] != 0 else None; ff["kink_minus_peak"] = ff["breakpoint"] - sec["chi2_peak_w"]
    out["second"] = sec
    # the law in m^2: sigma_lin / sigma_lin(0), sigma / sigma(0), dE_h / dE_h(0), per_flip / per_flip(0) against m1^2 (first transition only) and m1^2 + m2^2 (all)
    m2 = S["m1"] ** 2 + S["m2"] ** 2; m1sq = S["m1"] ** 2
    law = {}
    for name, y in (("lin", S["lin"] / S["lin"][0]), ("sigma", S["sigma"] / S["sigma"][0]), ("heat", S["dEh"] / S["dEh"][0] if S["dEh"][0] != 0 else None),
                    ("per_flip", (S["per_flip"] / S["per_flip"][0]) if "per_flip" in S else None), ("flips", (S["flips"] / S["flips"][0]) if "flips" in S else None), ("nl", S["nl"] / S["nl"][0])):
        if y is None:
            continue
        ok = np.isfinite(y)
        A = np.vstack([m2[ok], np.ones(ok.sum())]).T; cc, res, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        resid = float(np.sqrt(np.mean((A @ cc - y[ok]) ** 2)))
        # the first transition alone: up to the mode-1 departure
        dep1 = (rs["departures"].get("1") or None)
        if dep1:
            sel = ok & (S["step"] <= dep1)
        else:
            sel = ok
        A1 = np.vstack([m1sq[sel], np.ones(sel.sum())]).T; c1, *_ = np.linalg.lstsq(A1, y[sel], rcond=None)
        # the second transition alone: after the mode-1 departure, against m2^2 with m1^2 held in the intercept
        if dep1 and (ok & (S["step"] > dep1)).sum() > 8:
            s2 = ok & (S["step"] > dep1); A2 = np.vstack([S["m2"][s2] ** 2, S["m1"][s2] ** 2, np.ones(s2.sum())]).T; c2, *_ = np.linalg.lstsq(A2, y[s2], rcond=None)
            k2 = float(-c2[0]); k2_m1 = float(-c2[1])
        else:
            k2 = k2_m1 = None
        law[name] = dict(k_all=float(-cc[0]), intercept_all=float(cc[1]), rms_resid_all=resid, corr_all=float(np.corrcoef(m2[ok], y[ok])[0, 1]) if m2[ok].std() > 0 else None,
                         k_first=float(-c1[0]), intercept_first=float(c1[1]), k_second_m2=k2, k_second_m1=k2_m1, m2_max=float(np.nanmax(m2)), m1_max=float(np.nanmax(m1sq)))
    out["m2_law"] = law
    # post hoc (2026-10-28T10:30Z, after the first Part 3 readings): the same linear law against other ordering variables, both layers' magnetizations
    # entering: the product m_v m_h summed over the two modes (the mode's energy), the spin-weighted frozen fraction (N_v m_v^2 + N_h m_h^2) / (N_v + N_h),
    # the plain mean (m_v^2 + m_h^2) / 2 and the hidden m_h^2; k and the rms residual per variable, to find the variable whose k is the same across shapes
    alt = {}
    if S.get("m1h") is not None and S.get("m2h") is not None:
        nv, nh = cfg["n_v"], cfg["nh"]
        variables = {"mv2": m2, "mv_mh": S["m1"] * S["m1h"] + S["m2"] * S["m2h"], "frozen": (nv * (S["m1"] ** 2 + S["m2"] ** 2) + nh * (S["m1h"] ** 2 + S["m2h"] ** 2)) / (nv + nh),
                     "mean2": 0.5 * (S["m1"] ** 2 + S["m2"] ** 2 + S["m1h"] ** 2 + S["m2h"] ** 2), "mh2": S["m1h"] ** 2 + S["m2h"] ** 2}
        for name, y in (("lin", S["lin"] / S["lin"][0]), ("sigma", S["sigma"] / S["sigma"][0]), ("per_flip", (S["per_flip"] / S["per_flip"][0]) if "per_flip" in S else None), ("flips", (S["flips"] / S["flips"][0]) if "flips" in S else None)):
            if y is None:
                continue
            alt[name] = {}
            ok = np.isfinite(y)
            for vn, x in variables.items():
                A = np.vstack([x[ok], np.ones(ok.sum())]).T; cc, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
                alt[name][vn] = dict(k=float(-cc[0]), intercept=float(cc[1]), rms_resid=float(np.sqrt(np.mean((A @ cc - y[ok]) ** 2))), x_max=float(np.nanmax(x)))
    out["m2_law_alt"] = alt
    out["_series"] = dict(step=S["step"].tolist(), w1=S["w1"].tolist(), w2=S["w2"].tolist(), chi1=S["chi1"].tolist(), chi2=S["chi2"].tolist(), sigma=S["sigma"].tolist(), lin=S["lin"].tolist(),
                          nl=S["nl"].tolist(), dEh=S["dEh"].tolist(), m1=S["m1"].tolist(), m2=S["m2"].tolist(), m1h=S["m1h"].tolist() if S.get("m1h") is not None else None, m2h=S["m2h"].tolist() if S.get("m2h") is not None else None, per_flip=S["per_flip"].tolist() if "per_flip" in S else None,
                          flips=S["flips"].tolist() if "flips" in S else None)
    return out


def part3_rows():
    """The control rows: main's paper rows at the five shapes (read in place) and this task's paper rows (N 200 rerun, N 400 new)."""
    dirs = []
    for shape in PART3_MAIN_SHAPES:
        ds, nh = NQ.SHAPES[shape]
        for d in sorted((NONEQ_ROOT / "runs").glob(f"{ds}_paper_nh{nh}_s*")):
            if (d / "log.txt").exists() and "done" in open(d / "log.txt").read():
                dirs.append(d)
    for d in finished_rows():
        cfg = jload(d / "config.json")
        if cfg["arm"] == "paper":
            dirs.append(d)
    return dirs


def part3_summary():
    rows = [kink_of_row(d) for d in part3_rows()]
    groups = {}
    for r in rows:
        key = f"{r['n_v']}_{r['nh']}_{'task' if r['root'].endswith(EXP) else 'main'}"
        groups.setdefault(key, []).append(r)
    summ = {}
    for key, rs in groups.items():
        g = dict(n_v=rs[0]["n_v"], nh=rs[0]["nh"], ratio=rs[0]["ratio"], N=rs[0]["N"], n=len(rs), seeds=[r["seed"] for r in rs], root=rs[0]["root"])
        F = [r["first"] for r in rs]
        g["first"] = dict(kink_w=NQ.gstats([f["fit_sigma"]["breakpoint"] for f in F if f.get("fit_sigma")]), chi_peak_w=NQ.gstats([f["chi_peak_w"] for f in F]),
                          kink_minus_peak=NQ.gstats([f.get("kink_minus_peak") for f in F]), kink_minus_onset=NQ.gstats([f.get("kink_minus_onset") for f in F]),
                          slope_before=NQ.gstats([f["fit_sigma"]["slope_before"] for f in F if f.get("fit_sigma")]), slope_after=NQ.gstats([f["fit_sigma"]["slope_after"] for f in F if f.get("fit_sigma")]),
                          slope_factor=NQ.gstats([f.get("slope_factor") for f in F]), z=NQ.gstats([f["fit_sigma"]["z_change"] for f in F if f.get("fit_sigma")]),
                          n_significant=int(sum(1 for f in F if f.get("fit_sigma") and abs(f["fit_sigma"]["z_change"]) > 3)),
                          lin_kink_w=NQ.gstats([f["fit_lin"]["breakpoint"] for f in F if f.get("fit_lin")]), lin_slope_factor=NQ.gstats([f["fit_lin"].get("slope_factor") for f in F if f.get("fit_lin")]),
                          per_flip_kink_w=NQ.gstats([f["fit_per_flip"]["breakpoint"] for f in F if f.get("fit_per_flip")]), per_flip_slope_factor=NQ.gstats([f["fit_per_flip"].get("slope_factor") for f in F if f.get("fit_per_flip")]),
                          per_flip_z=NQ.gstats([f["fit_per_flip"]["z_change"] for f in F if f.get("fit_per_flip")]),
                          sigma_peak_over_init=NQ.gstats([f["sigma_at_first_peak"] / f["sigma_init"] for f in F if f.get("sigma_at_first_peak")]))
        Sx = [r["second"] for r in rs]
        g["second"] = dict(n_with_peak=int(sum(1 for s in Sx if s.get("chi2_peak_w") is not None and not s.get("peak_at_end"))), n_peak_at_end=int(sum(1 for s in Sx if s.get("peak_at_end"))),
                           departure_mode1=NQ.gstats([s["departure_mode1"] for s in Sx]), chi2_peak_w=NQ.gstats([s.get("chi2_peak_w") for s in Sx if not s.get("peak_at_end")]),
                           chi2_peak_step=NQ.gstats([s.get("chi2_peak_step") for s in Sx if not s.get("peak_at_end")]),
                           kink_w=NQ.gstats([s["fit_sigma"]["breakpoint"] for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]),
                           kink_minus_peak=NQ.gstats([s["fit_sigma"].get("kink_minus_peak") for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]),
                           slope_factor=NQ.gstats([s["fit_sigma"].get("slope_factor") for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]),
                           z=NQ.gstats([s["fit_sigma"]["z_change"] for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]),
                           n_significant=int(sum(1 for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end") and abs(s["fit_sigma"]["z_change"]) > 3)),
                           slope_before=NQ.gstats([s["fit_sigma"]["slope_before"] for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]),
                           slope_after=NQ.gstats([s["fit_sigma"]["slope_after"] for s in Sx if s.get("fit_sigma") and not s.get("peak_at_end")]))
        g["first"]["slope_after_rel"] = NQ.gstats([f.get("slope_after_rel") for f in F]); g["first"]["slope_before_rel"] = NQ.gstats([f.get("slope_before_rel") for f in F])
        g["m2_law_alt"] = {}
        for name in ("lin", "sigma", "per_flip", "flips"):
            L = [r["m2_law_alt"].get(name) for r in rs if r.get("m2_law_alt", {}).get(name)]
            if L:
                g["m2_law_alt"][name] = {vn: dict(k=NQ.gstats([x[vn]["k"] for x in L]), rms_resid=NQ.gstats([x[vn]["rms_resid"] for x in L]), x_max=NQ.gstats([x[vn]["x_max"] for x in L])) for vn in L[0]}
        g["m2_law"] = {}
        for name in ("lin", "sigma", "heat", "per_flip", "flips", "nl"):
            L = [r["m2_law"].get(name) for r in rs if r["m2_law"].get(name)]
            if L:
                g["m2_law"][name] = dict(k_all=NQ.gstats([x["k_all"] for x in L]), k_first=NQ.gstats([x["k_first"] for x in L]), k_second_m2=NQ.gstats([x["k_second_m2"] for x in L]),
                                         k_second_m1=NQ.gstats([x["k_second_m1"] for x in L]), rms_resid_all=NQ.gstats([x["rms_resid_all"] for x in L]), corr_all=NQ.gstats([x["corr_all"] for x in L]),
                                         m2_max=NQ.gstats([x["m2_max"] for x in L]))
        summ[key] = g
    return dict(rows=[{k: v for k, v in r.items() if k != "_series"} for r in rows], groups=summ, series={r["id"] + ("_main" if r["root"].endswith("e4_rkm_noneq") else ""): r["_series"] for r in rows})


def cmd_analyze(a):
    p1 = part1_summary(); p2 = perturb_summary(); p3 = part3_summary()
    # the rerun control against main's rows: the sigma series equal?
    repro = {}
    for d in finished_rows():
        cfg = jload(d / "config.json")
        if cfg["arm"] != "paper":
            continue
        d0 = NONEQ_ROOT / "runs" / d.name
        if (d0 / "metrics.csv").exists():
            M1, _ = C.load_run(d); M0, _ = C.load_run(d0)
            n = min(M1["step"].size, M0["step"].size)
            same_steps = bool(np.array_equal(M1["step"][:n], M0["step"][:n]))
            f = np.isfinite(M1["sig_sigma_per_spin"][:n]) & np.isfinite(M0["sig_sigma_per_spin"][:n])
            repro[d.name] = dict(same_steps=same_steps, n=int(n), max_abs_diff_sigma=float(np.max(np.abs(M1["sig_sigma_per_spin"][:n][f] - M0["sig_sigma_per_spin"][:n][f]))) if f.any() else None,
                                 max_abs_diff_weff=float(np.max(np.abs(M1["weff_u1"][:n] - M0["weff_u1"][:n]))), max_abs_diff_chi=float(np.max(np.abs(M1["chi_u1"][:n][f] - M0["chi_u1"][:n][f]))) if f.any() else None)
    out = dict(analyzed_at=utcnow(), part1=dict(rows=p1["rows"], groups=p1["groups"], comparison=p1["comparison"]), part2=p2, part3=dict(rows=p3["rows"], groups=p3["groups"]), reproduction=repro)
    jdump(out, ROOT / "analysis.json")
    jdump(dict(part1=p1["series"], part3=p3["series"]), ROOT / "series.json")
    write_tables(out)
    print(json.dumps(dict(part1=p1["comparison"], part2={k: {kk: vv for kk, vv in v.items() if kk in ("frac_lower", "frac_lower_resolved", "gradient_frac", "slope_rule")} for k, v in p2.get("shapes", {}).items()},
                          part3={k: dict(kink_minus_peak=v["first"]["kink_minus_peak"], slope_factor=v["first"]["slope_factor"], second=v["second"].get("kink_minus_peak"), k_lin=v["m2_law"].get("lin", {}).get("k_all")) for k, v in p3["groups"].items()},
                          repro=repro), indent=1, default=str)[:8000])


def f3(x, fmt="{:.3g}"):
    return NQ.f3(x, fmt)


def write_tables(an):
    L = ["# Tables (task clln-e4-rkm-dissipation)", "", "## Part 1: sigma per flip against the ordered magnetization under the four rules (analysis.json part1)", "",
         "Each row: shape, rule, n seeds; the end values over the init (sigma per flip, sigma per sweep per spin, flips per sweep), the final m along the ordered mode (u_pl for paper, hebb, surr; u1 for rwalk), the final w_eff along u1, the final round-trip alignment cos_round, the reconstruction proxy at the end, the rms per-update Frobenius step and the displacement.", "",
         "| shape | rule | n | per-flip end/init | sigma end/init | flips end/init | m end | w_eff end | cos_round end | recon end | step rms (S) | displacement (S) |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(an["part1"]["groups"]):
        g = an["part1"]["groups"][key]
        L.append(f"| {g['shape']} | {g['arm']} | {g['n']} | {f3(g['per_flip_end_over_init'])} | {f3(g['sigma_end_over_init'])} | {f3(g['flips_end_over_init'])} | {f3(g['m_end'])} | {f3(g['w_end'])} | {f3(g['cos_round_end'])} | {f3(g['recon_end'])} | {f3(g['dw_rms_mean'], '{:.2e}')} | {f3(g['w_disp_end'], '{:.3e}')} |")
    L += ["", "### Matched-m comparison: sigma per flip over its init at equal m (the rule minus the control, seed means on the common m grid)", ""]
    for shape, c in an["part1"]["comparison"].items():
        L.append(f"**{shape}** (m grid {c['m_grid'][0]} to {c['m_grid'][-1]} by 0.05; control per-flip over init on the grid: " + ", ".join(f"{x:.3f}" if np.isfinite(x) else "-" for x in c["control_pf_vs_m"]) + ")")
        L.append("")
        L.append("| rule | n matched | mean diff | max |diff| | within 0.1 | at the control's final m: m, control, rule, diff |"); L.append("|---|---|---|---|---|---|")
        for arm, r in c["arms"].items():
            e = r["diff_at_control_end"]
            etxt = "{:.2f}, {:.3f}, {:.3f}, {:+.3f}".format(e["m"], e["control"], e["arm"], e["diff"]) if e else "-"
            L.append(f"| {arm} | {r['n_matched']} | {f3(r['mean_diff'])} | {f3(r['max_abs_diff'])} | {r['within_band']} | {etxt} |")
        L.append("")
    if an["part2"]:
        L += ["## Part 2: the trained control W against perturbations (perturb.json, analysis.json part2)", "",
              "| shape | n seeds | E (rms per pair) | per flip | eps | frac lower (equal error) | frac lower among resolved | gradient pairs | slope d(per flip)/dE along the rule | along the data term | along the negative term |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for sh, g in an["part2"]["shapes"].items():
            for e in PERTURB_EPS_RANDOM:
                k = f"{e:g}"
                if k not in g["frac_lower"]:
                    continue
                L.append(f"| {sh} | {len(g['seeds'])} | {f3(g['E'], '{:.3e}')} | {f3(g['per_flip'], '{:.3e}')} | {k} | {f3(g['frac_lower'][k])} | {f3(g['frac_lower_resolved'][k])} | {f3(g['gradient_frac'][k])} | {f3(g['slope_rule'])} | {f3(g['slope_data'])} | {f3(g['slope_neg'])} |")
        L.append("")
    L += ["## Part 3: the kink (analysis.json part3)", "",
          "| N_v | N_h | ratio | rows | n | first: kink w | chi peak w | kink - peak | kink - 1 | slope before / after | factor | z | n sig | per-flip kink w, factor | lin factor | sigma at peak / init | second: n peaks | chi2 peak w | kink2 w | kink2 - peak2 | factor2 | z2 | k_lin all | k_lin first | k_lin second (m2^2) | k_sigma all | k_per_flip all | k_flips all |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(an["part3"]["groups"], key=lambda k: (an["part3"]["groups"][k]["N"], an["part3"]["groups"][k]["ratio"], k)):
        g = an["part3"]["groups"][key]; F = g["first"]; Sx = g["second"]; ml = g["m2_law"]
        L.append(f"| {g['n_v']} | {g['nh']} | {g['ratio']:.3g} | {'task' if key.endswith('task') else 'main'} | {g['n']} | {f3(F['kink_w'])} | {f3(F['chi_peak_w'])} | {f3(F['kink_minus_peak'])} | {f3(F['kink_minus_onset'])} | {f3(F['slope_before'])} / {f3(F['slope_after'])} | {f3(F['slope_factor'])} | {f3(F['z'])} | {F['n_significant']} | {f3(F['per_flip_kink_w'])}, {f3(F['per_flip_slope_factor'])} | {f3(F['lin_slope_factor'])} | {f3(F['sigma_peak_over_init'])} | "
                 f"{Sx['n_with_peak']} | {f3(Sx['chi2_peak_w'])} | {f3(Sx['kink_w'])} | {f3(Sx['kink_minus_peak'])} | {f3(Sx['slope_factor'])} | {f3(Sx['z'])} | {f3(ml.get('lin', {}).get('k_all'))} | {f3(ml.get('lin', {}).get('k_first'))} | {f3(ml.get('lin', {}).get('k_second_m2'))} | {f3(ml.get('sigma', {}).get('k_all'))} | {f3(ml.get('per_flip', {}).get('k_all'))} | {f3(ml.get('flips', {}).get('k_all'))} |")
    L += ["", "### The law of sigma_lin / init = 1 - k x against the ordering variable x (post hoc, both layers' magnetizations): k and the rms residual per shape", "",
          "| N_v | N_h | ratio | rows | n | x = m_v^2 (declared) | x = m_v m_h | x = frozen fraction (N_v m_v^2 + N_h m_h^2)/(N_v + N_h) | x = (m_v^2 + m_h^2)/2 | x = m_h^2 | flips: k on frozen | per flip: k on frozen | slope after / sigma_init | slope before / sigma_init |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(an["part3"]["groups"], key=lambda k: (an["part3"]["groups"][k]["N"], an["part3"]["groups"][k]["ratio"], k)):
        g = an["part3"]["groups"][key]; A = g.get("m2_law_alt", {}).get("lin", {}); Fl = g.get("m2_law_alt", {}).get("flips", {}); Pf = g.get("m2_law_alt", {}).get("per_flip", {})
        cell = lambda d: (f3(d["k"]) + " (resid " + f3(d["rms_resid"], "{:.2g}") + ")") if d else "-"
        L.append(f"| {g['n_v']} | {g['nh']} | {g['ratio']:.3g} | {'task' if key.endswith('task') else 'main'} | {g['n']} | {cell(A.get('mv2'))} | {cell(A.get('mv_mh'))} | {cell(A.get('frozen'))} | {cell(A.get('mean2'))} | {cell(A.get('mh2'))} | {cell(Fl.get('frozen'))} | {cell(Pf.get('frozen'))} | {f3(g['first'].get('slope_after_rel'))} | {f3(g['first'].get('slope_before_rel'))} |")
    if an.get("reproduction"):
        L += ["", "## The rerun control against main's rows (the same streams)", "", "| row | same steps | n | max |d sigma| | max |d w_eff| | max |d chi| |", "|---|---|---|---|---|---|"]
        for k, r in sorted(an["reproduction"].items()):
            L.append(f"| {k} | {r['same_steps']} | {r['n']} | {f3(r['max_abs_diff_sigma'], '{:.1e}')} | {f3(r['max_abs_diff_weff'], '{:.1e}')} | {f3(r['max_abs_diff_chi'], '{:.1e}')} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n")


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    an = jload(ROOT / "analysis.json"); ser = jload(ROOT / "series.json")
    colors = {"paper": "C3", "hebb": "C0", "rwalk": "C2", "rwalk_iso": "C7", "surr": "C1"}
    # Part 1: per shape, sigma per flip over init against m (ordered mode) and against w_eff; flips and sigma too
    rows = an["part1"]["rows"]
    fig, axes = plt.subplots(3, len(PART1_SHAPES), figsize=(5.5 * len(PART1_SHAPES), 12), squeeze=False)
    for j, shape in enumerate(PART1_SHAPES):
        for rid, r in rows.items():
            if r["shape"] != shape:
                continue
            s = ser["part1"][rid]; c = colors[r["arm"]]; lab = r["arm"] if r["seed"] == 0 else None
            axes[0, j].plot(s["m"], s["per_flip"], color=c, alpha=0.6, lw=1, label=lab)
            axes[1, j].plot(s["w1"], s["per_flip"], color=c, alpha=0.6, lw=1, label=lab)
            axes[2, j].plot(s["m"], s["flips"], color=c, alpha=0.6, lw=1, label=lab)
            axes[2, j].plot(s["m"], s["sigma"], color=c, alpha=0.35, lw=1, ls="--")
        ds, nh = SHAPES[shape]; n_v = C.DATASETS[ds]["n_v"]
        axes[0, j].set_title(f"{shape}: (N_v, N_h) = ({n_v}, {nh})"); axes[0, j].set_xlabel("|m| along the ordered mode (u_pl; rwalk: u1)"); axes[0, j].set_ylabel("sigma per flip / init")
        axes[1, j].set_xlabel("w_eff along u1"); axes[1, j].set_ylabel("sigma per flip / init")
        axes[2, j].set_xlabel("|m| along the ordered mode"); axes[2, j].set_ylabel("flips per sweep / init (solid); sigma / init (dashed)")
        for ax in axes[:, j]:
            ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_rules.png", dpi=110); plt.close(fig)
    # Part 1b: the matched-m difference and the alignment / reconstruction
    fig, axes = plt.subplots(2, len(PART1_SHAPES), figsize=(5.5 * len(PART1_SHAPES), 8), squeeze=False)
    for j, shape in enumerate(PART1_SHAPES):
        c = an["part1"]["comparison"].get(shape)
        if c:
            axes[0, j].plot(c["m_grid"], c["control_pf_vs_m"], color="C3", lw=2, label="paper (control)")
            for arm, r in c["arms"].items():
                axes[0, j].plot(c["m_grid"], np.array(c["control_pf_vs_m"]) + np.array(r["diff_vs_m"]), color=colors[arm], marker="o", ms=3, label=arm)
            axes[0, j].axhline(1.0, color="k", lw=0.5)
        for rid, r in rows.items():
            if r["shape"] != shape:
                continue
            s = ser["part1"][rid]; cc = colors[r["arm"]]; lab = r["arm"] if r["seed"] == 0 else None
            axes[1, j].plot(s["m"], s["cos_round"], color=cc, alpha=0.6, lw=1, label=lab)
            axes[1, j].plot(s["m"], np.array(s["recon"]) - s["recon"][0], color=cc, alpha=0.4, lw=1, ls="--")
        axes[0, j].set_title(f"{shape}: seed means on the m grid"); axes[0, j].set_xlabel("|m|"); axes[0, j].set_ylabel("sigma per flip / init"); axes[0, j].legend(fontsize=8); axes[0, j].grid(alpha=0.3)
        axes[1, j].set_xlabel("|m|"); axes[1, j].set_ylabel("cos_round (solid); recon proxy - init (dashed)"); axes[1, j].legend(fontsize=8); axes[1, j].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_matched.png", dpi=110); plt.close(fig)
    # Part 2
    if an["part2"] and (ROOT / "perturb").exists():
        P = perturb_rows()
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
        for key, rec in P.items():
            c = "C3" if rec["shape"] == "n200_b" else "C0"
            for eps, mk in zip(PERTURB_EPS_RANDOM, ("o", "s")):
                xs = [x["dE"] / rec["E"] for r in rec["random"] if r["eps"] == eps for x in (r["plus"], r["minus"])]
                ys = [x["d_per_flip"] / rec["per_flip"] for r in rec["random"] if r["eps"] == eps for x in (r["plus"], r["minus"])]
                axes[0].plot(xs, ys, mk, ms=3, alpha=0.5, color=c, label=f"{rec['shape']} eps {eps}" if rec["seed"] == 0 else None)
            for name, ls in (("rule", "-"), ("data", "--"), ("neg", ":")):
                rr = sorted(rec["rule"][name], key=lambda r: r["eps"])
                axes[1].plot([r["dE"] / rec["E"] for r in rr], [r["d_per_flip"] / rec["per_flip"] for r in rr], ls=ls, marker=".", color=c, alpha=0.7, label=f"{rec['shape']} {name}" if rec["seed"] == 0 else None)
                axes[2].plot([r["eps"] for r in rr], [r["d_per_flip"] / rec["per_flip"] for r in rr], ls=ls, marker=".", color=c, alpha=0.7, label=f"{rec['shape']} {name}" if rec["seed"] == 0 else None)
        axes[0].axhline(0, color="k", lw=0.5); axes[0].axvline(0, color="k", lw=0.5); axes[0].set_xlabel("(E' - E) / E"); axes[0].set_ylabel("d(sigma per flip) / per flip"); axes[0].set_title("random directions and their antipodes"); axes[0].legend(fontsize=8)
        axes[1].axhline(0, color="k", lw=0.5); axes[1].axvline(0, color="k", lw=0.5); axes[1].set_xlabel("(E' - E) / E"); axes[1].set_ylabel("d(sigma per flip) / per flip"); axes[1].set_title("along the rule's directions"); axes[1].legend(fontsize=7)
        axes[2].axhline(0, color="k", lw=0.5); axes[2].axvline(0, color="k", lw=0.5); axes[2].set_xlabel("eps (of ||W||_F, signed)"); axes[2].set_ylabel("d(sigma per flip) / per flip"); axes[2].set_title("along the rule's directions against eps"); axes[2].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_perturb.png", dpi=110); plt.close(fig)
    # Part 3: sigma against w_eff with the kink and the peak per shape (a grid of 4 columns), and the law against the ordered energy sum m_v m_h
    groups = an["part3"]["groups"]; p3rows = an["part3"]["rows"]
    keys = sorted(groups, key=lambda k: (groups[k]["ratio"], groups[k]["N"], k))
    ncol = 4; nrow = int(math.ceil(len(keys) / ncol))
    for which in ("kink", "law"):
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.6 * ncol, 3.8 * nrow), squeeze=False)
        for j, key in enumerate(keys):
            ax = axes[j // ncol, j % ncol]; g = groups[key]
            for r in p3rows:
                if f"{r['n_v']}_{r['nh']}_{'task' if r['root'].endswith(EXP) else 'main'}" != key:
                    continue
                sid = r["id"] + ("_main" if r["root"].endswith("e4_rkm_noneq") else ""); s_ = ser["part3"][sid]
                w1 = np.array(s_["w1"]); sg = np.array(s_["sigma"]); lin = np.array(s_["lin"])
                if which == "kink":
                    ax.plot(w1, sg / sg[0], color="C3", alpha=0.6, lw=1, label="sigma / init" if r["seed"] == 0 else None)
                    ax.plot(w1, lin / lin[0], color="C3", alpha=0.3, lw=1, ls="--", label="lin / init" if r["seed"] == 0 else None)
                    f = r["first"].get("fit_sigma")
                    if f:
                        ax.axvline(f["breakpoint"], color="C3", alpha=0.4, lw=1)
                    if r["first"].get("chi_peak_w"):
                        ax.axvline(r["first"]["chi_peak_w"], color="k", alpha=0.3, lw=1, ls=":")
                    if r["second"].get("chi2_peak_w") and not r["second"].get("peak_at_end"):
                        ax.axvline(r["second"]["chi2_peak_w"], color="C0", alpha=0.3, lw=1, ls=":")
                else:
                    if s_.get("m1h") is None:
                        continue
                    x = np.array(s_["m1"]) * np.array(s_["m1h"]) + np.array(s_["m2"]) * np.array(s_["m2h"])
                    ax.plot(x, lin / lin[0], color="C3", alpha=0.6, lw=1, label="sigma_lin / init" if r["seed"] == 0 else None)
                    ax.plot(x, np.array(s_["dEh"]) / s_["dEh"][0], color="C0", alpha=0.5, lw=1, ls="--", label="heat / init" if r["seed"] == 0 else None)
                    if s_.get("per_flip"):
                        ax.plot(x, np.array(s_["per_flip"]) / s_["per_flip"][0], color="C2", alpha=0.5, lw=1, ls=":", label="per flip / init" if r["seed"] == 0 else None)
                        ax.plot(x, np.array(s_["flips"]) / s_["flips"][0], color="C7", alpha=0.5, lw=1, ls="-.", label="flips / init" if r["seed"] == 0 else None)
            ax.set_title(f"({g['n_v']}, {g['nh']}) ratio {g['ratio']:.3g}, {key.split('_')[-1]}", fontsize=9); ax.grid(alpha=0.3); ax.legend(fontsize=7)
            if which == "kink":
                ax.set_xlabel("w_eff along u1 (red line: kink; black dotted: chi peak; blue dotted: chi_u2 peak)"); ax.set_ylabel("over the init")
                if g["n_v"] != g["nh"]:
                    ax.set_ylim(0.1, 1.05)
            else:
                ax.set_xlabel("ordered energy  m_v1 m_h1 + m_v2 m_h2"); ax.set_ylabel("over the init")
                xx = np.linspace(0, 0.4, 5); ax.plot(xx, 1 - 2 * xx, "k:", lw=1, label="1 - 2 x")
                if g["n_v"] != g["nh"]:
                    ax.set_ylim(0.1, 1.05)
        for j in range(len(keys), nrow * ncol):
            axes[j // ncol, j % ncol].axis("off")
        fig.tight_layout(); fig.savefig(ROOT / "figures" / f"part3_{which}.png", dpi=110); plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.5))
    for key in keys:
        g = groups[key]; F = g["first"]; mk = "o" if key.endswith("main") else "s"
        alt = g.get("m2_law_alt", {}).get("lin", {})
        for vn, c, dx in (("mv_mh", "C3", 1.0), ("frozen", "C0", 1.05), ("mv2", "C7", 0.95)):
            if alt.get(vn) and alt[vn]["k"]:
                axes[3].errorbar([g["ratio"] * dx], [alt[vn]["k"]["mean"]], yerr=[alt[vn]["k"]["sd"]], marker=mk, color=c, capsize=3, mfc=("none" if vn != "mv_mh" else c))
        if F.get("slope_after_rel"):
            axes[1].errorbar([g["ratio"] * 1.05], [F["slope_after_rel"]["mean"]], yerr=[F["slope_after_rel"]["sd"]], marker=mk, color="C0", capsize=3, mfc="none")
        if F["kink_minus_peak"]:
            axes[0].errorbar([g["ratio"]], [F["kink_minus_peak"]["mean"]], yerr=[F["kink_minus_peak"]["sd"]], marker=mk, color="C3", capsize=3)
        if F["slope_factor"]:
            axes[1].errorbar([g["ratio"]], [F["slope_factor"]["mean"]], yerr=[F["slope_factor"]["sd"]], marker=mk, color="C3", capsize=3)
        kl = g["m2_law"].get("lin", {}).get("k_all")
        if kl:
            axes[2].errorbar([g["ratio"]], [kl["mean"]], yerr=[kl["sd"]], marker=mk, color="C3", capsize=3)
        k2 = g["m2_law"].get("lin", {}).get("k_second_m2")
        if k2 and k2["n"]:
            axes[2].errorbar([g["ratio"] * 1.05], [k2["mean"]], yerr=[k2["sd"]], marker=mk, color="C0", capsize=3, mfc="none")
    axes[0].axhspan(-0.08, -0.04, color="k", alpha=0.1, label="declared band"); axes[0].set_xscale("log"); axes[0].set_xlabel("N_h / N_v"); axes[0].set_ylabel("kink w_eff - chi peak w_eff"); axes[0].legend(fontsize=8); axes[0].set_title("kink location (circles main, squares task)", fontsize=9)
    axes[1].set_xscale("log"); axes[1].set_yscale("symlog", linthresh=1); axes[1].set_xlabel("N_h / N_v"); axes[1].set_ylabel("red: slope after / slope before; blue open: slope after / sigma_init (per unit w_eff)"); axes[1].set_title("slope factor of sigma against w_eff", fontsize=9)
    axes[3].set_xscale("log"); axes[3].set_xlabel("N_h / N_v"); axes[3].set_ylabel("k in sigma_lin / init = 1 - k x"); axes[3].set_title("the law's k against the ordering variable x: red filled x = sum m_v m_h; blue open x = frozen fraction; grey open x = m_v^2", fontsize=8); axes[3].axhline(2.0, color="k", ls=":", lw=0.8)
    axes[2].set_xscale("log"); axes[2].set_xlabel("N_h / N_v"); axes[2].set_ylabel("k in sigma_lin / init = 1 - k (m1^2 + m2^2)"); axes[2].set_title("the m^2 law (red: all; blue open: second transition, m2^2)", fontsize=9)
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part3_ratio.png", dpi=110); plt.close(fig)
    print("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_dissipation_agent",
             task="clln-edges E4 (task clln-e4-rkm-dissipation): the dissipation per flip under four learning rules, the fixed point against the entropy production, the kink; CPU only, single-thread torch lanes on logical cores 12, 13, 14, 4, 6, 7, 8 (from 08:00Z 2026-10-28), no GPU process",
             proc_pattern="e4_rkm_dissipation.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8, note="the standing direction (2026-10-27): the RKM experiments outrank every other job; this task holds cores 12, 13, 14, 4, 6, 7, 8 (coordinator's brief, 2026-10-28); the theory scout 28-29, the effort 2 pool 0, 2, 3, 5 and the card, the release replica 9-11 and 25-27; no pace rule (the replica's pace logged read-only)"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM question (whether learning lowers the dissipation per flip as a principle); rows costed in results/e4_rkm_dissipation/bench.json")
    jdump(d, COORD); print("coord", COORD)


def cmd_status(a):
    done = finished_rows(); live = [p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" not in open(p).read()]
    print(f"done {len(done)} live {len(live)} {live}")


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["n200_b", "n400_r16b"]); p.add_argument("--arms", nargs="+", default=list(ARMS)); p.add_argument("--n-upd", type=int, default=20)
    sub.add_parser("declare")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default="")
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int); p.add_argument("--tag", default=""); p.add_argument("--fresh", action="store_true")
    p = sub.add_parser("perturb"); p.add_argument("--shapes", nargs="+", default=["n200_b", "n200_a"]); p.add_argument("--seeds", nargs="+", type=int, default=SEEDS["n200"]); p.add_argument("--fresh", action="store_true")
    sub.add_parser("queue"); sub.add_parser("analyze"); sub.add_parser("figures"); sub.add_parser("status")
    p = sub.add_parser("coord"); p.add_argument("--cores", type=int, default=7)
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
