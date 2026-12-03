"""Task clln-e4-rkm-detector: which quantity a chip can physically measure that carries the heat flow's kink at a feature's onset, how precisely
and how fast it detects the onset against the susceptibility peak, whether it counts features, what it costs; the comparator bank's own supply
energy as a readout-free detector; and the size law of the finite-size critical enhancement (docs/E4_PHASE.md Parts S, V and X; the author,
2026-10-28: "the entropy production thread and dissipation per flip thread ... keep progressing on it").

Built on the dissipation scout's driver (experiments/e4_rkm_dissipation.py: its `Run`, rows, shapes, rates and readers), whose machinery
`install()` moves to this task's root; the rows re-run here are the dissipation scout's control rows on the SAME random stream (their standard
columns reproduce the landed rows to the digit; checked by `verify`), with the detector readings recorded at every chi checkpoint by `det_chain`
(a copy of rkm_noneq.run_chain's loop with the same draws, plus the per-sweep readings below).

The three chip-measurable readings per sweep (Part 1), per layer and total:
  (a) flips     the number of comparators that changed state (a digital counter);
  (b) fwi       the flip-weighted comparator input, sum over the flipped comparators of their input voltage REFERRED TO THE NEW STATE,
                q = sum_flipped s'_j a_j with a_j = z_j / sigma_t the link argument (z_j the relaxed voltage at the comparator input, sigma_t that
                layer's threshold noise): since s'_j - s_j = 2 s'_j on a flipped node, q_L = (1 / 2) sum_j (s'_j - s_j) a_j = lin_L / L1 EXACTLY
                (rkm_noneq.run_chain's linearized half-step log ratio), so q_h + q_v = sigma_lin / L1, the two-temperature heat flow in link units,
                and in volts V_L = sigma_t,L q_L; the UNSIGNED form u = sum_flipped |a_j| (what an accumulator of |z| at flip events reads without the
                new state) is recorded beside it;
  (c) sigma     the full entropy production (the reference, the control-variate estimate of the landed rows);
  plus (d) ebank, the comparator bank's supply energy per sweep (Part 2): every comparator's decision energy E(|z_j|, flip or hold) from the
                ngspice StrongARM curve (`comparator`), summed over the bank; the per-checkpoint histograms of |z| for flipped and held
                comparators per layer are stored so the bank energy can be recomputed under any energy curve.
Per reading and checkpoint: the mean, the within-chain per-sweep variance, the integrated autocorrelation time, the between-chain standard error.
Part 3: a static planted-coupling scan (rkm_noneq.planted_instance, the circuit chain, 128 chains x 300 sweeps, burn 75: the dissip-theory scout's
static arm, which records the heat's parts; the fss driver's `sample_chi` records no heat) recording the linearized heat, the two layers'
fluctuation heats, the bulk variances, chi and chi_within per layer and the magnetizations, 12 points at a 0.02 grid across the onset plus the init.
Commands: declare, amend, bench, comparator, verify, run, static, noise, queue, lane, analyze, figures, tables, coord, status.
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
from experiments import e4_rkm_dissipation as D  # noqa: E402
from experiments import e4_rkm_dissip_theory as T  # noqa: E402
from experiments import e4_rkm_dissip_theory_reader as TR  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_detector"
ROOT = results_dir(EXP)
DISS_ROOT = results_dir("e4_rkm_dissipation")
COORD = Path("coord/clln_edges_rkm_detector_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
L1 = Q.L1_PROBIT
BETA = 0.1; HALF = 0.5; SIGMA0 = 1e-3; G_LEAK = 1e-4
CORES = [12, 13, 14]

# Part 1 rows: the dissipation scout's shapes (paper arm), three seeds; N 200 then N 400
PART1_SHAPES = ["n200_b", "n200_a", "n200_d", "n400_r2b", "n400_r2a", "n400_r16b", "n400_r16a"]
PART1_SEEDS = [0, 1, 2]
# the N 1000 noise chains (the per-sweep noise of each reading at a larger size, on static planted instances; the N 1000 training rows are cut
# by the brief's order unless time remains)
NOISE_SHAPES = [(2000, 500), (500, 2000), (1000, 1000)]
NOISE_W = [0.0, 1.0, 1.3]
# Part 3 static scan: the ratio-4 pair and the diagonal at N = sqrt(N_v N_h) 400, 800, 1600, 2000; 12 points at 0.02 across the onset plus the init
PART3_N = [400, 800, 1600, 2000]
PART3_W = [0.0] + [round(0.94 + 0.02 * i, 2) for i in range(12)]
PART3_W_FINE = sorted(set(PART3_W + [1.09, 1.11, 1.13, 1.15]))      # amendment 1: the 0.01 grid across the dip at N >= 1600 (the dip's half width is 0.04 at N 800)


def part3_w(N):
    return PART3_W_FINE if N >= 1600 else PART3_W
PART3_SEEDS = [0, 1]
LOG_EDGES = np.round(np.arange(-4.0, 1.55, 0.1), 3)        # bins of log10 |a| (link units); underflow and overflow bins outside
_ORIG = {}


def part3_shapes(N):
    return [(2 * N, N // 2), (N // 2, 2 * N), (N, N)]


def install():
    """The dissipation driver's machinery (and the scouts' under it) moved to this task's root."""
    if _ORIG:
        return
    D.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, D_ROOT=D.ROOT)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; D.ROOT = ROOT


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]; D.ROOT = _ORIG["D_ROOT"]
    _ORIG.clear()
    D.restore()


def sigma_t_of(n_v, n_h):
    """The comparator threshold noise per layer, volts: the hidden comparators' sigma_t,h = half / sqrt(beta N_v), the visible sigma_t,v = half / sqrt(beta N_h)."""
    return HALF / math.sqrt(BETA * n_v), HALF / math.sqrt(BETA * n_h)


# ---------------------------------------------------------------------------------------------------------------------
# the comparator energy curve (Part 2) and the recording chain
# ---------------------------------------------------------------------------------------------------------------------
class EnergyCurve:
    """E(|dv|, flipped) in joules from the ngspice curve (`comparator_curve.json`): linear interpolation in log10 |dv| between the measured
    magnitudes, |dv| clipped to the measured range; `variant` 'sr' (the NOR SR latch holds the previous state) or 'bare' (Part O's circuit)."""

    def __init__(self, rec, variant="sr"):
        rows = rec["variants"][variant]["rows"]
        mags = sorted({r["dv_abs_V"] for r in rows})
        self.logx = np.log10(np.array(mags))
        def mean_of(kind):
            return np.array([np.mean([r["E_decision_J"] for r in rows if r["dv_abs_V"] == m and r["kind"] == kind]) for m in mags])
        self.e_flip = mean_of("flip"); self.e_hold = mean_of("hold"); self.variant = variant
        self.t_flip = torch.tensor(self.e_flip); self.t_hold = torch.tensor(self.e_hold); self.t_logx = torch.tensor(self.logx)

    def _interp(self, logx, table):
        x = logx.clamp(float(self.t_logx[0]), float(self.t_logx[-1]))
        idx = torch.searchsorted(self.t_logx, x, right=True).clamp(1, self.t_logx.numel() - 1)
        x0 = self.t_logx[idx - 1]; x1 = self.t_logx[idx]; y0 = table[idx - 1]; y1 = table[idx]
        return y0 + (y1 - y0) * (x - x0) / (x1 - x0)

    def energy(self, z_abs, flipped):
        """z_abs (B, N) volts, flipped (B, N) bool -> joules per comparator."""
        lx = torch.log10(z_abs.clamp_min(1e-12))
        return torch.where(flipped, self._interp(lx, self.t_flip), self._interp(lx, self.t_hold))

    def energy_np(self, z_abs, flipped):
        return self.energy(torch.as_tensor(z_abs, dtype=torch.float64), torch.as_tensor(flipped, dtype=torch.bool)).numpy()


def load_curve(variant="sr"):
    p = ROOT / "comparator_curve.json"
    return EnergyCurve(jload(p), variant) if p.exists() else None


def reading_stats(x, max_lag=40):
    """A per-sweep reading x (T', B) over independent chains: the mean, the within-chain per-sweep variance, the integrated autocorrelation time
    (Sokal's window on the pooled chains), the between-chain standard error of the mean, and the sweeps per reading for a 1 percent relative error
    on ONE chain, var_t (1 + 2 (tau - 1) / 2 ...): with tau_int = 1 + 2 sum rho the variance of a S-sweep mean is var_t tau_int / S."""
    x = np.asarray(x, dtype=float)
    mean = float(x.mean()); var_t = float(x.var(0, ddof=1).mean()) if x.shape[0] > 1 else float("nan")
    tau = float(rkm.integrated_autocorr(x, max_lag=min(max_lag, x.shape[0] // 2))) if x.shape[0] > 4 else float("nan")
    chain_means = x.mean(0); se = float(chain_means.std(ddof=1) / math.sqrt(x.shape[1])) if x.shape[1] > 1 else float("nan")
    rel_sd = math.sqrt(var_t) / abs(mean) if mean != 0 and var_t == var_t else float("nan")
    s1 = (rel_sd / 0.01) ** 2 * tau if rel_sd == rel_sd and tau == tau else float("nan")
    return dict(mean=mean, var_t=var_t, tau=tau, se=se, rel_sd_sweep=rel_sd, sweeps_1pct=s1)


READINGS = ("flips", "flips_h", "flips_v", "q", "q_h", "q_v", "u", "u_h", "u_v", "ebank", "ebank_h", "ebank_v", "sigma_raw", "lin_raw", "dEh_raw")


def det_chain(chain, v0, n_sweeps, gen, dirs_v=None, dirs_h=None, burn=75, curve=None, sigma_t=None, fields=False, h0=None, chain_means_from=None, hist=True):
    """rkm_noneq.run_chain's loop (the same draws: one (B, N_h) then one (B, N_v) uniform per sweep, so the standard ChainRecord is bit-identical)
    with the detector readings per sweep and chain: the flip counts, the signed and unsigned flip-weighted link arguments, the bank energy (when a
    curve and sigma_t are given), the |a| histograms per layer for flipped and held comparators over the post-burn sweeps, and with `fields` the
    dissip-theory scout's field-times-response accumulators (run_chain_fields) plus the within-chain projection variances. With `chain_means_from`
    = t0 the record carries the PER-CHAIN time means <v>_c and <h>_c over the sweeps t >= t0 (rkm_noneq.run_chain's `chain_means_from`, the same
    definition; task clln-e4-rkm-dissip-size: the ordered energy of every singular pair and the exact frozen fraction on the size ladder's rows),
    the random stream unchanged. With `hist` False the |a| histograms are not accumulated (the bucketize and bincount of every post-burn sweep,
    about a third of the chain's cost at N 1000; the histogram arrays come back as zeros)."""
    v = v0.double(); Bn = v.shape[0]
    W = chain.W; gh = chain.gain_h(); gv = chain.gain_v()
    bh = chain.b + chain.field_h; av_ = chain.a + chain.field_v; sh_ = chain.shift_h; sv_ = chain.shift_v
    h = chain.sample_h(v, gen) if h0 is None else h0.double()
    n_h, n_v = chain.n_h, chain.n_v
    edges = torch.tensor(LOG_EDGES, dtype=torch.float64); nb = edges.numel() + 1
    want_hist = hist is not False
    hist = {k: torch.zeros(nb, dtype=torch.int64) for k in ("h_flip", "h_hold", "v_flip", "v_hold")}
    per = {k: [] for k in ("nf_h", "nf_v", "q_h", "q_v", "u_h", "u_v", "e_h", "e_v", "sig_h", "sig_v", "lin_h", "lin_v", "dE_h", "dE_v", "fl_h", "fl_v")}
    mv, mh = [], []
    sth, stv = sigma_t if sigma_t is not None else (None, None)
    acc = None
    if fields:
        acc = {k: torch.zeros(Bn, n, dtype=torch.float64) for k, n in (("Fh_h", n_h), ("Fh", n_h), ("h", n_h), ("ah", n_h), ("ah2", n_h), ("Fv_v", n_v), ("Fv", n_v), ("v", n_v), ("av", n_v), ("av2", n_v))}
    n_acc = 0
    cm_v = torch.zeros(Bn, n_v, dtype=torch.float64) if chain_means_from is not None else None
    cm_h = torch.zeros(Bn, n_h, dtype=torch.float64) if chain_means_from is not None else None; n_cm = 0
    for t in range(n_sweeps):
        Fh = v @ W
        ah = (Fh + bh[None]) * gh[None] + sh_[None]
        p, L = chain.p_and_L(ah)
        uu = torch.rand(ah.shape, generator=gen, dtype=torch.float64)
        h_new = torch.where(uu < p, 1.0, -1.0).double(); dh = h_new - h; flh = dh != 0
        per["sig_h"].append(0.5 * (dh * L).sum(1)); per["lin_h"].append(0.5 * L1 * (dh * ah).sum(1)); per["dE_h"].append(-(Fh * dh).sum(1) - dh @ bh)
        per["fl_h"].append(flh.double().mean(1)); per["nf_h"].append(flh.sum(1).double())
        aha = ah.abs()
        per["q_h"].append(torch.where(flh, h_new * ah, torch.zeros_like(ah)).sum(1)); per["u_h"].append(torch.where(flh, aha, torch.zeros_like(ah)).sum(1))
        if curve is not None and sth is not None:
            per["e_h"].append(curve.energy(aha * sth, flh).sum(1))
        Fv = h_new @ W.T
        av = (Fv + av_[None]) * gv[None] + sv_[None]
        p, L = chain.p_and_L(av)
        uu = torch.rand(av.shape, generator=gen, dtype=torch.float64)
        v_new = torch.where(uu < p, 1.0, -1.0).double(); dv = v_new - v; flv = dv != 0
        per["sig_v"].append(0.5 * (dv * L).sum(1)); per["lin_v"].append(0.5 * L1 * (dv * av).sum(1)); per["dE_v"].append(-(Fv * dv).sum(1) - dv @ av_)
        per["fl_v"].append(flv.double().mean(1)); per["nf_v"].append(flv.sum(1).double())
        ava = av.abs()
        per["q_v"].append(torch.where(flv, v_new * av, torch.zeros_like(av)).sum(1)); per["u_v"].append(torch.where(flv, ava, torch.zeros_like(av)).sum(1))
        if curve is not None and stv is not None:
            per["e_v"].append(curve.energy(ava * stv, flv).sum(1))
        if t >= burn:
            if want_hist:
                lh = torch.bucketize(torch.log10(aha.clamp_min(1e-300)), edges); lv = torch.bucketize(torch.log10(ava.clamp_min(1e-300)), edges)
                hist["h_flip"] += torch.bincount(lh[flh], minlength=nb); hist["h_hold"] += torch.bincount(lh[~flh], minlength=nb)
                hist["v_flip"] += torch.bincount(lv[flv], minlength=nb); hist["v_hold"] += torch.bincount(lv[~flv], minlength=nb)
            if acc is not None:
                acc["Fh_h"] += (Fh + bh[None]) * h_new; acc["Fh"] += Fh + bh[None]; acc["h"] += h_new; acc["ah"] += ah; acc["ah2"] += ah ** 2
                acc["Fv_v"] += (Fv + av_[None]) * v_new; acc["Fv"] += Fv + av_[None]; acc["v"] += v_new; acc["av"] += av; acc["av2"] += av ** 2
            n_acc += 1
        if cm_v is not None and t >= chain_means_from:
            cm_v += v_new; cm_h += h_new; n_cm += 1
        h, v = h_new, v_new
        if dirs_v is not None:
            mv.append(v @ dirs_v)
        if dirs_h is not None:
            mh.append(h @ dirs_h)
    st = lambda xs: torch.stack(xs).numpy() if xs else np.zeros((n_sweeps, Bn, 0))
    P = {k: st(vv) for k, vv in per.items() if vv}
    rec = Q.ChainRecord(mv=st(mv), mh=st(mh), sig_h=P["sig_h"], sig_v=P["sig_v"], lin_h=P["lin_h"], lin_v=P["lin_v"], dE_h=P["dE_h"], dE_v=P["dE_v"], flip_h=P["fl_h"], flip_v=P["fl_v"], v=v, h=h)
    if cm_v is not None and n_cm > 0:
        rec.v_cmean = cm_v / n_cm; rec.h_cmean = cm_h / n_cm
    series = dict(flips=P["nf_h"] + P["nf_v"], flips_h=P["nf_h"], flips_v=P["nf_v"], q=P["q_h"] + P["q_v"], q_h=P["q_h"], q_v=P["q_v"], u=P["u_h"] + P["u_v"], u_h=P["u_h"], u_v=P["u_v"],
                  sigma_raw=P["sig_h"] + P["sig_v"], lin_raw=P["lin_h"] + P["lin_v"], dEh_raw=P["dE_h"])
    if "e_h" in P:
        series.update(ebank=P["e_h"] + P["e_v"], ebank_h=P["e_h"], ebank_v=P["e_v"])
    det = dict(stats={k: reading_stats(x[burn:]) for k, x in series.items()},
               hist={k: v_.numpy() for k, v_ in hist.items()}, n_hist_sweeps=n_acc, chains=Bn,
               identity_err=float(np.max(np.abs(P["lin_h"] - L1 * P["q_h"])) / max(float(np.max(np.abs(P["lin_h"]))), 1e-300)),
               identity_err_v=float(np.max(np.abs(P["lin_v"] - L1 * P["q_v"])) / max(float(np.max(np.abs(P["lin_v"]))), 1e-300)))
    if acc is not None:
        for k in acc:
            acc[k] /= n_acc
        fluct_h = (acc["Fh_h"] - acc["Fh"] * acc["h"]).sum(1); mean_h = (acc["Fh"] * acc["h"]).sum(1)
        fluct_v = (acc["Fv_v"] - acc["Fv"] * acc["v"]).sum(1); mean_v = (acc["Fv"] * acc["v"]).sum(1)
        det["fields"] = dict(fluct_h=float(fluct_h.mean()), fluct_v=float(fluct_v.mean()), mean_h=float(mean_h.mean()), mean_v=float(mean_v.mean()),
                             fluct_h_se=float(fluct_h.std() / math.sqrt(Bn)), fluct_v_se=float(fluct_v.std() / math.sqrt(Bn)),
                             var_ah=float((acc["ah2"] - acc["ah"] ** 2).mean()), var_av=float((acc["av2"] - acc["av"] ** 2).mean()),
                             mean_h_per_node_sq=float((acc["h"] ** 2).mean()), mean_v_per_node_sq=float((acc["v"] ** 2).mean()))
        if dirs_v is not None and dirs_v.shape[1] > 0:
            Mv = rec.mv[burn:, :, 0]; Mh = rec.mh[burn:, :, 0]
            det["fields"].update(chi_v=float(Mv.var()), chi_within_v=float(Mv.var(0).mean()), chiabs_v=float((Mv ** 2).mean() - np.abs(Mv.mean(0)).mean() ** 2),
                                 chi_h=float(Mh.var()), chi_within_h=float(Mh.var(0).mean()), chiabs_h=float((Mh ** 2).mean() - np.abs(Mh.mean(0)).mean() ** 2),
                                 m_v=float(np.abs(Mv.mean(0)).mean() / math.sqrt(n_v)), m_h=float(np.abs(Mh.mean(0)).mean() / math.sqrt(n_h)),
                                 m_v_rms=float(np.sqrt((Mv ** 2).mean()) / math.sqrt(n_v)), m_h_rms=float(np.sqrt((Mh ** 2).mean()) / math.sqrt(n_h)))
    return rec, det


def bank_energy_from_hist(hist, n_sweeps, chains, curve, sigma_t):
    """The bank's energy per sweep recomputed from the stored |a| histograms (bin centres in log10 |a|; the under- and overflow bins at the edges)."""
    centres = np.concatenate([[LOG_EDGES[0] - 0.05], LOG_EDGES[:-1] + 0.05, [LOG_EDGES[-1] + 0.05]])
    tot = 0.0; parts = {}
    for layer, st in (("h", sigma_t[0]), ("v", sigma_t[1])):
        z = 10.0 ** centres * st
        e = float((hist[f"{layer}_flip"] * curve.energy_np(z, np.ones(z.size, bool))).sum() + (hist[f"{layer}_hold"] * curve.energy_np(z, np.zeros(z.size, bool))).sum()) / (n_sweeps * chains)
        parts[layer] = e; tot += e
    return tot, parts


# ---------------------------------------------------------------------------------------------------------------------
# the rows (Part 1): the dissipation scout's control row with the detector readings at every chi checkpoint
# ---------------------------------------------------------------------------------------------------------------------
class DetRun(D.Run):
    """The dissipation scout's paper row (the same stream, the same standard columns) with the detector readings; the per-checkpoint histograms
    and reading statistics are kept in memory and written to det.npz / det.json at every save."""

    def __init__(self, *a, curve=None, **k):
        super().__init__(*a, **k)
        self.curve = curve; self.sigma_t = sigma_t_of(self.n_v, self.nh)
        self.det_rows = []; self.det_hist = []
        self.config["detector"] = dict(sigma_t_h_V=self.sigma_t[0], sigma_t_v_V=self.sigma_t[1], curve_variant=(curve.variant if curve else None), readings=list(READINGS), log_edges=LOG_EDGES.tolist())
        jdump(self.config, self.dir / "config.json")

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
        rec, det = det_chain(ch, v0, n, gen, dirs_v=dirs_v, dirs_h=dirs_h, burn=burn, curve=self.curve, sigma_t=self.sigma_t)
        out = self._moments(rec.mv[:, :, :k] / self.n_v, burn, k, self.n_v)
        out["hidden"] = self._moments(rec.mh[:, :, :k] / self.nh, burn, k, self.nh)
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
                     beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()),
                     M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        extra.update(dw_rms=math.sqrt(self._dw2 / self._dw_n) if self._dw_n else float("nan"), w_disp=float((m.W.detach() - self.W0_t).norm()),
                     w_norm=float(m.W.detach().norm()), a_norm=float(m.a.detach().norm()), b_norm=float(m.b.detach().norm()))
        self._dw2 = 0.0; self._dw_n = 0
        # the detector readings: scalar summaries into the metrics row, the histograms into det.npz
        for name, stt in det["stats"].items():
            for kk in ("mean", "var_t", "tau", "se", "rel_sd_sweep", "sweeps_1pct"):
                extra[f"det_{name}_{kk}"] = stt[kk]
        extra["det_identity_err"] = det["identity_err"]; extra["det_identity_err_v"] = det["identity_err_v"]
        # the within-chain chi along u1 / v1 (the critical enhancement's variable on the trained rows)
        extra["chi_within_u1"] = float(rec.mv[burn:, :, 0].var(0).mean()); extra["chi_within_v1"] = float(rec.mh[burn:, :, 0].var(0).mean())
        self.det_hist.append(dict(n_sweeps=det["n_hist_sweeps"], chains=det["chains"], **{k: v_ for k, v_ in det["hist"].items()}))
        self._extra = extra
        return out

    def save(self):
        super().save()
        if self.det_hist:
            steps = [r["step"] for r in self.metrics if "det_flips_mean" in r]
            np.savez(self.dir / "det.npz", steps=np.array(steps), log_edges=LOG_EDGES, chains=np.array([h["chains"] for h in self.det_hist]), n_sweeps=np.array([h["n_sweeps"] for h in self.det_hist]),
                     **{k: np.array([h[k] for h in self.det_hist]) for k in ("h_flip", "h_hold", "v_flip", "v_hold")})


def make_run(shape, seed, steps=None, tag="", curve=None):
    ds, nh = D.shape_of(shape)
    S = D.run_setting(ds, nh, shape)
    return DetRun(ds, "paper", nh, seed, "cpu", S, D.get_rates(), steps=steps, tag=tag, every=25, curve=curve)


# ---------------------------------------------------------------------------------------------------------------------
# static points (Part 3 and the N 1000 noise chains)
# ---------------------------------------------------------------------------------------------------------------------
_Z_CACHE = {}


def planted_parts(n_v, n_h, seed):
    """Z, u0, v0 of rkm_noneq.planted_W for (n_v, n_h, seed), drawn once per process (the same stream as planted_W: W = sigma0 (Z + c u0 v0^T))."""
    key = (n_v, n_h, seed)
    if key not in _Z_CACHE:
        g = torch.Generator().manual_seed(seed)
        Z = torch.randn(n_v, n_h, generator=g, dtype=torch.float64)
        u0 = torch.where(torch.rand(n_v, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(n_v)
        v0 = torch.where(torch.rand(n_h, generator=g) < 0.5, 1.0, -1.0).double() / math.sqrt(n_h)
        _Z_CACHE.clear(); _Z_CACHE[key] = (Z, u0, v0)
    return _Z_CACHE[key]


def planted_fast(n_v, n_h, w_target, seed, tol=2e-4, c_max=400.0):
    """rkm_noneq.planted_instance's W family (W = sigma0 (Z + c u0 v0^T), Z cached per seed) with the top singular pair from ARPACK (warm-started
    on the previous iterate) and a secant-plus-bisection root search on c stopped at |w_eff - w_target| < tol (the landed scouts' 60 full SVDs per
    point cost minutes at N 2000); the same chain family."""
    Z, u0, v0 = planted_parts(n_v, n_h, seed)
    state = dict(v=None)
    def weff_of(c):
        W = SIGMA0 * (Z + c * u0[:, None] * v0[None, :])
        from scipy.sparse.linalg import svds
        U, S, Vt = svds(W.numpy(), k=3, v0=state["v"])
        o = np.argsort(-S); U, S, Vt = U[:, o], S[o], Vt[o]
        sgn = np.sign(U[np.argmax(np.abs(U[:, 0])), 0]) or 1.0
        u1, v1 = U[:, 0] * sgn, Vt[0] * sgn; state["v"] = (v1 if n_h <= n_v else u1).copy()      # ARPACK's start vector lives in the smaller dimension
        return Q.effective_coupling_circuit(Q.CircuitChain(W, beta=BETA, g_leak=G_LEAK), u1), W, u1, v1, S
    if w_target is None or w_target == 0.0:
        c = 0.0; w, W, u1, v1, S = weff_of(0.0)
    else:
        lo, hi = 0.0, c_max; w_lo = weff_of(lo)[0]; w_hi = weff_of(hi)[0]
        assert w_lo < w_target < w_hi, (w_lo, w_target, w_hi)
        # secant steps inside the bracket, a bisection step when the secant leaves it
        c = lo + (w_target - w_lo) * (hi - lo) / (w_hi - w_lo)
        for _ in range(60):
            w, W, u1, v1, S = weff_of(c)
            if abs(w - w_target) < tol:
                break
            if w < w_target:
                lo, w_lo = c, w
            else:
                hi, w_hi = c, w
            c_sec = lo + (w_target - w_lo) * (hi - lo) / (w_hi - w_lo)
            c = c_sec if lo < c_sec < hi else 0.5 * (lo + hi)
    fam = Q.machine_family(W, n_v, n_h, SIGMA0, BETA, G_LEAK)
    return dict(W=W, c=c, u1=u1, v1=v1, weff=dict(circuit=w), family=fam, sv=S[:3].tolist())


def static_point(n_v, n_h, w_target, seed, curve=None, chains=128, sweeps=300, burn=75):
    """One planted-coupling point (rkm_noneq.planted_instance's family: the circuit at beta 0.1, leak 1e-4 S, sigma0 1e-3 S; w_target 0.0 = the random
    init), the detector chain with the field accumulators from random +-1 visible starts (the dissip-theory scout's static arm)."""
    inst = planted_fast(n_v, n_h, None if w_target == 0.0 else w_target, seed)
    ch = inst["family"]["circuit"]
    gen = torch.Generator().manual_seed(1000 + seed)
    v0 = torch.where(torch.rand(chains, n_v, generator=gen) < 0.5, 1.0, -1.0).double()
    dv = torch.tensor(inst["u1"], dtype=torch.float64)[:, None]; dh = torch.tensor(inst["v1"], dtype=torch.float64)[:, None]
    t0 = time.time()
    rec, det = det_chain(ch, v0, sweeps, gen, dirs_v=dv, dirs_h=dh, burn=burn, curve=curve, sigma_t=sigma_t_of(n_v, n_h), fields=True)
    ent = Q.entropy_summary(rec, burn, n_v + n_h)
    out = dict(n_v=n_v, n_h=n_h, seed=seed, w_target=w_target, weff=inst["weff"]["circuit"], c=inst["c"], sv=inst["sv"], chains=chains, sweeps=sweeps, burn=burn,
               sigma=ent["sigma_cv"], sigma_se=ent["sigma_cv_se"], sigma_lin=ent["sigma_lin_cv"], sigma_lin_se=ent["sigma_lin_se"], heat=ent["dE_h"], heat_se=ent["dE_h_se"],
               flips_h=ent["flip_h"], flips_v=ent["flip_v"], flips=ent["flip_h"] * n_h + ent["flip_v"] * n_v,
               gain_h=float(ch.gain_h().mean()), gain_v=float(ch.gain_v().mean()), beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()),
               stats=det["stats"], identity_err=det["identity_err"], seconds=time.time() - t0, sigma_t=sigma_t_of(n_v, n_h))
    out.update(det["fields"])
    out["e"] = out["m_v"] * out["m_h"]; out["f"] = (n_v * out["m_v"] ** 2 + n_h * out["m_h"] ** 2) / (n_v + n_h)
    out["hist"] = {k: v_.tolist() for k, v_ in det["hist"].items()}; out["n_hist_sweeps"] = det["n_hist_sweeps"]
    return out


def static_path(nv, nh, seed, kind="static"):
    return ROOT / kind / f"{kind}_{nv}_{nh}_s{seed}.json"


def run_static_file(nv, nh, seed, ws, kind="static", chains=128, sweeps=300, burn=75, log_dir=None):
    """One JSON per (shape, seed) with every point of the scan; resumable point by point through a partial file."""
    p = static_path(nv, nh, seed, kind); p.parent.mkdir(parents=True, exist_ok=True)
    part = p.with_suffix(".partial.json")
    rows = jload(part)["rows"] if part.exists() else []
    done = {round(r["w_target"], 4) for r in rows}
    curve = load_curve()
    t0 = time.time()
    for w in ws:
        if round(w, 4) in done:
            continue
        r = static_point(nv, nh, w, seed, curve=curve, chains=chains, sweeps=sweeps, burn=burn)
        rows.append(r)
        print(f"{kind} ({nv},{nh}) s{seed} w {w:.2f} weff {r['weff']:.3f} m_v {r['m_v']:.3f} m_h {r['m_h']:.3f} sigma_lin {r['sigma_lin']:.4g} heat {r['heat']:.4g} fluct_v {r['fluct_v']:.4g} fluct_h {r['fluct_h']:.4g} "
              f"chiw_v {r['chi_within_v']:.3f} chiw_h {r['chi_within_h']:.3f} flips {r['flips']:.1f} {r['seconds']:.0f}s", flush=True)
        jdump(dict(n_v=nv, n_h=nh, seed=seed, kind=kind, rows=rows, written=utcnow()), part)
    jdump(dict(n_v=nv, n_h=nh, seed=seed, kind=kind, w_targets=list(ws), chains=chains, sweeps=sweeps, burn=burn, rows=rows, seconds=time.time() - t0, written=utcnow()), p)
    part.unlink(missing_ok=True)
    return p


def cmd_static(a):
    for s in a.shapes:
        nv, nh = (int(x) for x in s.split("_"))
        for seed in a.seeds:
            run_static_file(nv, nh, seed, a.weff or part3_w(round(math.sqrt(nv * nh))), kind="static", chains=a.chains, sweeps=a.sweeps, burn=a.burn)


def cmd_noise(a):
    for s in a.shapes:
        nv, nh = (int(x) for x in s.split("_"))
        for seed in a.seeds:
            run_static_file(nv, nh, seed, a.weff or NOISE_W, kind="noise", chains=a.chains, sweeps=a.sweeps, burn=a.burn)


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the StrongARM comparator's energy per decision against the input magnitude and the previous state (ngspice)
# ---------------------------------------------------------------------------------------------------------------------
COMP_MAGS = [1e-4, 1.5e-4, 2e-4, 3e-4, 5e-4, 7e-4, 1e-3, 1.5e-3, 2e-3, 3e-3, 5e-3, 7e-3, 1e-2, 1.5e-2, 2e-2, 3e-2, 5e-2, 7e-2, 1e-1, 2e-1, 3e-1, 5e-1]


def strongarm_sr_netlist(vdd, dv1, dv2, vcm, f_clk, c_load, n_cycles, tstep, variant="sr", wn=1.0e-6, wp=2.0e-6, l=65e-9, t_switch_cycle=2.0):
    """Part O's StrongARM latch (collapse driver `strongarm_netlist`: tail, input pair, cross-coupled pairs, precharge, two output inverters) with
    the inputs as PWL sources that carry the differential dv1 until clock cycle `t_switch_cycle` and dv2 after it (a 50 ps ramp), and, in the
    'sr' variant, a NOR SR latch on the inverter outputs (8 transistors; Q = NOR(yn, Qb), Qb = NOR(yp, Q): both inverter outputs low during the
    precharge hold the state, the decided one high sets it) whose outputs drive the loads c_load (the rail switches' gates); the 'bare' variant
    is Part O's circuit (the loads on yp / yn, no held state)."""
    from clln_edges.cells.spice_specs import bsim4_card, pmos65_card
    cards = bsim4_card() + "\n" + pmos65_card()
    T = 1.0 / f_clk; ts = t_switch_cycle * T; tstop = n_cycles * T
    def pwl(sign):
        a1 = vcm + sign * dv1 / 2; a2 = vcm + sign * dv2 / 2
        return f"PWL(0 {a1:.9g} {ts:.6g} {a1:.9g} {ts + 50e-12:.6g} {a2:.9g} {tstop:.6g} {a2:.9g})"
    L = [".title strongarm_ptm65_sr", cards, f"VDD vdd 0 {vdd}", f"VINP inp 0 {pwl(+1)}", f"VINN inn 0 {pwl(-1)}",
         f"VCLK clk 0 PULSE(0 {vdd} {0.25 * T:.6g} 20p 20p {0.5 * T - 20e-12:.6g} {T:.6g})"]
    dn = lambda name, d, g, s: f"M{name} {d} {g} {s} 0 NMOS_65 l={l:g} w={wn:g}"
    dp = lambda name, d, g, s: f"M{name} {d} {g} {s} vdd PMOS_65 l={l:g} w={wp:g}"
    L += [dn("0", "tail", "clk", "0"), dn("1", "p", "inp", "tail"), dn("2", "q", "inn", "tail"), dn("3", "outn", "outp", "p"), dn("4", "outp", "outn", "q"),
          dp("5", "outn", "outp", "vdd"), dp("6", "outp", "outn", "vdd"), dp("7", "outn", "clk", "vdd"), dp("8", "outp", "clk", "vdd"), dp("9", "p", "clk", "vdd"), dp("10", "q", "clk", "vdd"),
          dn("11", "yn", "outp", "0"), dp("12", "yn", "outp", "vdd"), dn("13", "yp", "outn", "0"), dp("14", "yp", "outn", "vdd")]
    if variant == "sr":
        # NOR2 (q_ = NOR(a, b)): pMOS series vdd -> mid -> out, nMOS parallel out -> 0
        def nor2(tag, out, a_, b_):
            return [dp(f"{tag}a", f"m{tag}", a_, "vdd"), dp(f"{tag}b", out, b_, f"m{tag}"), dn(f"{tag}c", out, a_, "0"), dn(f"{tag}d", out, b_, "0")]
        L += nor2("15", "sq", "yn", "sqb") + nor2("16", "sqb", "yp", "sq")
        L += [f"CLP sq 0 {c_load:g}", f"CLN sqb 0 {c_load:g}", ".ic v(sq)=0 v(sqb)=1"]
        saves = ".save v(clk) v(yp) v(yn) v(sq) v(sqb) i(vdd)"
    else:
        L += [f"CLP yp 0 {c_load:g}", f"CLN yn 0 {c_load:g}"]
        saves = ".save v(clk) v(yp) v(yn) i(vdd)"
    L += [".options gmin=1e-12 abstol=1e-13 vntol=1e-7 reltol=1e-4", saves, f".tran {tstep:g} {tstop:g} uic" if variant == "sr" else f".tran {tstep:g} {tstop:g}", ".end"]
    return "\n".join(L) + "\n"


def comparator_row(vdd, dv1, dv2, vcm, f_clk, c_load, variant, n_cycles=5, tstep=1e-12):
    """One transient: the decisions at cycles 0 and 1 see dv1, the cycles from 2 see dv2; the energy per decision from the rail over cycle 2
    (the first decision after the change: a flip when sign(dv2) != sign(dv1), a hold otherwise) and over cycle 3 (a hold at dv2 in both cases)."""
    T = 1.0 / f_clk
    net = strongarm_sr_netlist(vdd, dv1, dv2, vcm, f_clk, c_load, n_cycles, tstep, variant=variant)
    names = ["v(clk)", "v(yp)", "v(yn)", "i(vdd)"] + (["v(sq)", "v(sqb)"] if variant == "sr" else [])
    r = C.run_tran_vectors(net, names)
    tm = r["time"]; i_rail = -r["i(vdd)"]
    def integ(y, t0, t1):
        m = (tm >= t0) & (tm <= t1); return float(np.trapz(y[m], tm[m]))
    E = {k: vdd * integ(i_rail, k * T, (k + 1) * T) for k in range(n_cycles)}
    te = 2.25 * T; m = tm >= te; dy = (r["v(yp)"] - r["v(yn)"])[m]; tt = tm[m]
    j = np.where(np.abs(dy) > 0.5 * vdd)[0]
    t_dec = float(tt[j[0]] - te) if j.size else None; dec = float(np.sign(dy[j[0]])) if j.size else 0.0
    out = dict(variant=variant, dv1_V=dv1, dv2_V=dv2, dv_abs_V=abs(dv2), kind="flip" if np.sign(dv1) != np.sign(dv2) else "hold", polarity=int(np.sign(dv2)),
               E_cycles_J=[E[k] for k in range(n_cycles)], E_decision_J=E[2], E_hold_after_J=E[3], E_prev_J=E[1], t_decision_s=t_dec, decision_sign=dec,
               correct=bool(dec == np.sign(dv2)), seconds=r["seconds"], n_points=int(tm.size))
    if variant == "sr":
        ms = tm >= te; dq = (r["v(sq)"] - r["v(sqb)"])[ms]; j2 = np.where(np.sign(dq) == np.sign(dv2))[0]
        k_end = int(np.argmin(np.abs(tm - 2.99 * T)))
        out.update(sq_end=float(r["v(sq)"][k_end]), sqb_end=float(r["v(sqb)"][k_end]), sr_correct=bool(np.sign(r["v(sq)"][k_end] - r["v(sqb)"][k_end]) == np.sign(dv2)),
                   t_sr_s=float(tt[j2[0]] - te) if j2.size and np.sign(dv1) != np.sign(dv2) else None)
    return out


def cmd_comparator(a):
    """The energy per decision against |dv2| for both polarities, flip against hold, in both variants; the Part O protocol's cards, widths, 1 V,
    0.5 V common mode, 1 GHz clock, 10 fF loads."""
    os.sched_setaffinity(0, {a.core})
    vdd, vcm, f_clk, c_load = 1.0, 0.5, 1.0e9, 10e-15
    out = dict(vdd=vdd, vcm=vcm, f_clk=f_clk, c_load=c_load, dv_prev_abs_V=a.dv_prev, mags=a.mags or COMP_MAGS, protocol="5 clock cycles; decisions 0 and 1 at dv1 = +-dv_prev, the input switched over 50 ps at 2.0 T to dv2; E per decision = vdd x integral of the rail current over cycle 2 (2 T to 3 T), cycle 3 the hold check; the PTM 65 nm cards, wn 1 um, wp 2 um, l 65 nm (Part O)",
               variants={}, written=utcnow())
    for variant in a.variants:
        rows = []; t0 = time.time()
        for mag in out["mags"]:
            for pol in (+1, -1):
                for kind in ("flip", "hold"):
                    dv1 = (-pol if kind == "flip" else pol) * a.dv_prev; dv2 = pol * mag
                    row = comparator_row(vdd, dv1, dv2, vcm, f_clk, c_load, variant)
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ("variant", "dv_abs_V", "polarity", "kind", "E_decision_J", "E_hold_after_J", "t_decision_s", "correct")}), flush=True)
        out["variants"][variant] = dict(rows=rows, seconds=time.time() - t0)
        jdump(out, ROOT / "comparator_curve.json")
    print("wrote", ROOT / "comparator_curve.json")


# ---------------------------------------------------------------------------------------------------------------------
# declare, amend, bench, verify, run, queue, lane, coord, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists", p); return
    d = jload(Path(a.spec))
    d["declared_at"] = utcnow()
    jdump(d, p); print("declared", p)


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


def cmd_bench(a):
    """The cost of one static point per Part 3 shape and of one row checkpoint per Part 1 shape."""
    os.sched_setaffinity(0, {a.core}); torch.set_num_threads(1)
    out = dict(load=os.getloadavg()[0], at=utcnow(), static={}, rows={})
    curve = load_curve()
    for N in a.N:
        for (nv, nh) in part3_shapes(N):
            t0 = time.time(); r = static_point(nv, nh, 1.0, 0, curve=curve, chains=128, sweeps=a.sweeps, burn=a.sweeps // 4)
            dt = time.time() - t0; est = dt * 300 / a.sweeps
            out["static"][f"{nv}_{nh}"] = dict(seconds_bench=dt, sweeps=a.sweeps, est_point_s=est, est_file_h=est * len(PART3_W) / 3600, weff=r["weff"], m_v=r["m_v"])
            print(f"static ({nv},{nh}) {dt:.1f}s for {a.sweeps} sweeps -> {est:.0f}s per point, {est * len(PART3_W) / 3600:.2f} h per file", flush=True)
    for shape in a.shapes:
        r = make_run(shape, 0, steps=40, tag="bench", curve=curve); r.t0 = time.time()
        t0 = time.time(); r.checkpoint(0); t_chi = time.time() - t0
        t1 = time.time()
        for _ in range(20):
            r.update()
        t_upd = (time.time() - t1) / 20
        sch = D.SCHEDULE[D.family_of(shape)]; n_chi = sch["steps"] // sch["chi_schedule"][0][1]
        est = (t_chi * n_chi + t_upd * sch["steps"] + 0.02 * sch["steps"] / 25) / 3600
        out["rows"][shape] = dict(t_chi_s=t_chi, t_update_s=t_upd, n_chi=n_chi, est_row_h=est, n_v=r.n_v, nh=r.nh)
        print(f"row {shape} chi {t_chi:.2f}s update {t_upd * 1000:.1f}ms -> {est:.2f} h per row", flush=True)
    jdump(out, ROOT / "bench.json"); print("wrote", ROOT / "bench.json")


def cmd_verify(a):
    """A re-run row's standard columns against the landed dissipation row of the same id (bit for bit on sigma, lin, flips at every chi checkpoint)."""
    out = {}
    for d in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = d.parent
        if "bench" in d.name:
            continue
        other = DISS_ROOT / "runs" / d.name
        if not (other / "metrics.csv").exists():
            out[d.name] = dict(status="no landed twin"); continue
        M, cfg = C.load_run(d); M2, _ = C.load_run(other)
        n = min(M["step"].size, M2["step"].size)
        fin = np.isfinite(M["sig_sigma_per_spin"][:n]) & np.isfinite(M2["sig_sigma_per_spin"][:n])
        rec = dict(n_common=int(n), steps_equal=bool(np.array_equal(M["step"][:n], M2["step"][:n])))
        for col in ("sig_sigma_per_spin", "sig_sigma_lin_cv", "sig_flip_h", "sig_flip_v", "chi_u1", "weff_u1", "mabs_u1"):
            if col in M and col in M2:
                rec[col] = float(np.nanmax(np.abs(M[col][:n][fin] - M2[col][:n][fin])))
        out[d.name] = rec
        print(d.name, json.dumps(rec))
    jdump(out, ROOT / "verify.json")


def cmd_run(a):
    torch.set_num_threads(1)
    r = make_run(a.shape, a.seed, steps=a.steps, tag=a.tag, curve=load_curve())
    r.train()


def job_list():
    """The plan's jobs in queue order: Part 1 N 200 rows, Part 3 N 400 and 800 files, Part 1 N 400 rows, the N 1000 noise chains, Part 3 N 1600, then N 2000 (cut first)."""
    jobs = []
    for shape in [s for s in PART1_SHAPES if s.startswith("n200")]:
        for seed in PART1_SEEDS:
            jobs.append(dict(kind="row", shape=shape, seed=seed))
    for N in (400, 800):
        for (nv, nh) in part3_shapes(N):
            for seed in PART3_SEEDS:
                jobs.append(dict(kind="static", nv=nv, nh=nh, seed=seed))
    for shape in [s for s in PART1_SHAPES if s.startswith("n400")]:
        for seed in PART1_SEEDS:
            jobs.append(dict(kind="row", shape=shape, seed=seed))
    for (nv, nh) in NOISE_SHAPES:
        jobs.append(dict(kind="noise", nv=nv, nh=nh, seed=0))
    for N in (1600, 2000):
        for seed in PART3_SEEDS:
            for (nv, nh) in part3_shapes(N):
                jobs.append(dict(kind="static", nv=nv, nh=nh, seed=seed))
    for j in jobs:
        j["id"] = f"row_{j['shape']}_s{j['seed']}" if j["kind"] == "row" else f"{j['kind']}_{j['nv']}_{j['nh']}_s{j['seed']}"
    return jobs


def job_done(j):
    if j["kind"] == "row":
        ds, nh = D.shape_of(j["shape"]); d = ROOT / "runs" / C.run_id(ds, "paper", nh, j["seed"], "")
        return (d / "log.txt").exists() and "done" in open(d / "log.txt").read()
    return static_path(j["nv"], j["nh"], j["seed"], j["kind"]).exists()


def cmd_queue(a):
    jobs = job_list()
    (ROOT / "queue").mkdir(parents=True, exist_ok=True)
    jdump(dict(jobs=jobs, written=utcnow()), ROOT / "queue" / "jobs.json")
    for j in jobs:
        print(j["id"], "done" if job_done(j) else "todo")


def cmd_lane(a):
    """One lane: claim the next undone job (a mkdir lock per job id), run it, repeat; stops when `queue/stop` exists or nothing is left."""
    os.sched_setaffinity(0, {a.core}); torch.set_num_threads(1)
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
        jobs = [j for j in jload(ROOT / "queue" / "jobs.json")["jobs"] if not job_done(j) and (a.kinds is None or j["kind"] in a.kinds)]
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
            if picked["kind"] == "row":
                r = make_run(picked["shape"], picked["seed"], curve=load_curve()); r.train()
            else:
                run_static_file(picked["nv"], picked["nh"], picked["seed"], part3_w(round(math.sqrt(picked["nv"] * picked["nh"]))) if picked["kind"] == "static" else NOISE_W, kind=picked["kind"])
            say(f"job {picked['id']} done {time.time() - t0:.0f}s")
        except Exception as e:  # pragma: no cover
            say(f"job {picked['id']} FAILED {e!r}")
            (claims / picked["id"]).rename(claims / (picked["id"] + ".failed"))
    say("exit")


def cmd_coord(a):
    jobs = job_list(); n_done = sum(job_done(j) for j in jobs)
    doc = dict(agent="clln_edges_rkm_detector_agent",
               task=f"clln-edges E4 (task clln-e4-rkm-detector): the heat-flow kink's chip-measurable readings; {n_done}/{len(jobs)} jobs; three single-thread CPU lanes on cores 12, 13, 14, no GPU" + (f"; {a.note}" if a.note else ""),
               proc_pattern="e4_rkm_detector.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none"),
               granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8), requests_to_peer=[],
               marginal_utility="low: three single-thread chains, one per granted core; every extra core would shorten the plan by a third" if a.cores else "none: done")
    jdump(doc, COORD); print("coord", COORD, a.cores, "cores")


def cmd_status(a):
    for j in job_list():
        print(j["id"], "done" if job_done(j) else "todo")


# ---------------------------------------------------------------------------------------------------------------------
# analysis: the readings on a row, the offline kink, the online detector, the noise, the second feature, the bank, Part 3
# ---------------------------------------------------------------------------------------------------------------------
ROW_READINGS = ("sigma", "lin", "dEh", "flips", "q", "q_h", "q_v", "u", "ebank", "ebank_h", "ebank_v")
CHIP_READINGS = ("sigma", "flips", "q", "u", "ebank")


def row_series(d):
    """The per-chi-checkpoint series of a detector row (the dissipation scout's series plus the det columns); readings in per-sweep units for the
    whole network (flips per sweep, q in link units, ebank in joules), sigma and lin per spin (the scout's)."""
    S, M, cfg = D.series_of(d)
    fin = np.isfinite(M["chi_u1"])
    n = cfg["n_v"] + cfg["nh"]
    S["n_v"], S["nh"], S["n"] = cfg["n_v"], cfg["nh"], n
    for r in READINGS:
        if f"det_{r}_mean" in M:
            for kk in ("mean", "var_t", "tau", "se", "rel_sd_sweep", "sweeps_1pct"):
                S[f"det_{r}_{kk}"] = M[f"det_{r}_{kk}"][fin]
    for k in ("det_identity_err", "chi_within_u1", "chi_within_v1"):
        if k in M:
            S[k] = M[k][fin]
    # the readings as series (the chip's quantities)
    S["q"] = S.get("det_q_mean"); S["q_h"] = S.get("det_q_h_mean"); S["q_v"] = S.get("det_q_v_mean"); S["u"] = S.get("det_u_mean")
    S["ebank"] = S.get("det_ebank_mean"); S["ebank_h"] = S.get("det_ebank_h_mean"); S["ebank_v"] = S.get("det_ebank_v_mean")
    S["flips_det"] = S.get("det_flips_mean")
    return S, M, cfg


def first_window_indices(d, S):
    """The dissipation scout's first-kink window on the chi-checkpoint series: (a0, a1, a2) = the Bachtis window's first point, the first local chi
    peak, 1.5x the window past the peak; from NQ.row_summary."""
    rs = NQ.row_summary(d)
    if not rs.get("window") or not rs.get("first_peak"):
        return None, rs
    st = S["step"]; a0 = int(np.searchsorted(st, rs["window"][0])); a1 = int(np.searchsorted(st, rs["first_peak"]["step"])); a2 = min(st.size - 1, a1 + max((a1 - a0) // 2, 5))
    return (a0, a1, a2), rs


def two_segment_fit(x, y, min_pts=4):
    """NQ.two_segment_fit (the best continuous two-segment fit with the breakpoint on the grid of x) computed for every breakpoint at once from
    cumulative sums (the 3 x 3 normal equations per breakpoint, vectorized); the same breakpoint, slopes, residuals and standard error as the
    scout's lstsq version to roundoff (tested), 100x faster on the online detector's prefixes."""
    o = np.argsort(x); x = np.asarray(x, dtype=float)[o]; y = np.asarray(y, dtype=float)[o]; n = x.size
    if n < 2 * min_pts:
        return None
    xm = x.mean(); xc = x - xm                                  # centred for conditioning (the breakpoint grid shifts with it)
    A1 = np.vstack([xc, np.ones(n)]).T; c1, r1, *_ = np.linalg.lstsq(A1, y, rcond=None); ss1 = float(((A1 @ c1 - y) ** 2).sum())
    ks = np.arange(min_pts, n - min_pts); xb = xc[ks]; m = n - ks
    Sx, Sxx, Sy, Sxy, Syy = xc.sum(), (xc * xc).sum(), y.sum(), (xc * y).sum(), (y * y).sum()
    csx = np.cumsum(xc[::-1])[::-1]; csxx = np.cumsum((xc * xc)[::-1])[::-1]; csy = np.cumsum(y[::-1])[::-1]; csxy = np.cumsum((xc * y)[::-1])[::-1]
    Sx_s, Sxx_s, Sy_s, Sxy_s = csx[ks], csxx[ks], csy[ks], csxy[ks]
    S1 = Sx - n * xb; S2 = Sxx - 2 * xb * Sx + n * xb ** 2; T1 = Sx_s - m * xb; T2 = Sxx_s - 2 * xb * Sx_s + m * xb ** 2
    Y0 = np.full(ks.size, Sy); Y1 = Sxy - xb * Sy; Y2 = Sxy_s - xb * Sy_s
    M = np.zeros((ks.size, 3, 3)); M[:, 0, 0] = n; M[:, 0, 1] = M[:, 1, 0] = S1; M[:, 0, 2] = M[:, 2, 0] = T1; M[:, 1, 1] = S2; M[:, 1, 2] = M[:, 2, 1] = T2; M[:, 2, 2] = T2
    rhs = np.stack([Y0, Y1, Y2], 1)
    try:
        cc = np.linalg.solve(M, rhs[..., None])[..., 0]
    except np.linalg.LinAlgError:
        return NQ.two_segment_fit(x, y, min_pts)
    ss = Syy - (cc * rhs).sum(1); ss = np.where(np.isfinite(ss), ss, np.inf)
    j = int(np.argmin(ss)); k = int(ks[j]); c = cc[j]; ssb = float(max(ss[j], 0.0))
    dof = max(n - 3, 1); s2 = ssb / dof
    try:
        cov = s2 * np.linalg.inv(M[j]); se_change = math.sqrt(max(cov[2, 2], 0.0))
    except np.linalg.LinAlgError:
        se_change = float("nan")
    F = ((ss1 - ssb) / 2) / s2 if s2 > 0 else float("inf")
    return dict(breakpoint=float(x[k]), slope_before=float(c[1]), slope_after=float(c[1] + c[2]), slope_change=float(c[2]), slope_change_se=se_change,
                z_change=float(c[2] / se_change) if se_change > 0 else float("nan"), ss_two=ssb, ss_one=ss1, F=float(F), n=int(n))


def offline_kink(x, y, a0, a1, a2):
    """The two-segment fit on [a0, a2] with the breakpoint relative to the chi peak at a1, the slopes relative to y[0] (the init) and the relative
    fall from the init to the peak."""
    sel = slice(a0, a2 + 1)
    f = two_segment_fit(x[sel], y[sel])
    if not f:
        return None
    y0 = float(y[0])
    f.update(kink_minus_peak=float(f["breakpoint"] - x[a1]), kink_minus_onset=float(f["breakpoint"] - 1.0), slope_before_rel=f["slope_before"] / y0 if y0 else None,
             slope_after_rel=f["slope_after"] / y0 if y0 else None, slope_factor=(f["slope_after"] / f["slope_before"]) if f["slope_before"] else None,
             rel_fall_init_to_peak=float((y[0] - y[a1]) / y0) if y0 else None, y_init=y0, y_peak=float(y[a1]), x_peak=float(x[a1]))
    return f


def online_detect(x, y, start, end, z_thr=3.0, min_seg=4, hold=2, sign=None, factor_min=3.0):
    """The two-segment online fit: at every prefix [start, t] the best two-segment fit; two detection rules read from the same fits: 'z3' = the
    slope change has |z| >= z_thr (of the expected sign when given) for `hold` consecutive prefixes (the brief's rule, which at high precision
    trips on the critical rounding before the kink: a bend, not a kink), and 'z3f3' = the same with the slope FACTOR (after over before, same
    sign) at least factor_min (a kink); returns {rule: detection or None} and the z series."""
    zs = []; det = {"z3": None, "z3f3": None}; run = {"z3": 0, "z3f3": 0}
    for t in range(start + 2 * min_seg, end + 1):
        f = two_segment_fit(x[start: t + 1], y[start: t + 1], min_pts=min_seg)
        z = f["z_change"] if f else float("nan")
        ok = f is not None and np.isfinite(z) and abs(z) >= z_thr and (sign is None or np.sign(f["slope_change"]) == sign)
        fac = (f["slope_after"] / f["slope_before"]) if (f and f["slope_before"] != 0) else float("inf")
        okf = ok and (np.sign(f["slope_after"]) == np.sign(f["slope_before"]) or f["slope_before"] == 0) and (fac >= factor_min or f["slope_before"] == 0)
        zs.append((t, z, f["breakpoint"] if f else None, fac))
        for rule, cond in (("z3", ok), ("z3f3", okf)):
            run[rule] = run[rule] + 1 if cond else 0
            if run[rule] >= hold and det[rule] is None:
                det[rule] = dict(index=t, breakpoint=f["breakpoint"], z=z, slope_change=f["slope_change"], factor=fac)
    return det, zs


def latency_record(x, st, det, a1, kink_x):
    """det: {rule: detection}; one record per rule."""
    out = {}
    for rule, dd in det.items():
        if dd is None:
            out[rule] = dict(detected=False); continue
        i = dd["index"]
        out[rule] = dict(detected=True, index=int(i), step=int(st[i]), w=float(x[i]), w_minus_kink=float(x[i] - kink_x) if kink_x is not None else None, w_minus_peak=float(x[i] - x[a1]),
                         steps_minus_peak=int(st[i] - st[a1]), before_peak=bool(i < a1), in_rounding=bool(kink_x is not None and x[i] < kink_x - 0.05), breakpoint_at_detection=dd["breakpoint"], z=dd["z"], factor=dd["factor"])
    return out


def noisy_latencies(x, st, y, a0, a1, a2, kink_x, rel_noise, draws, seed, sign):
    """The online detector on the recorded series plus Gaussian noise of relative size rel_noise per checkpoint (a chip's reading precision), over
    draws; the detection fractions and the median w_minus_peak."""
    rng = np.random.default_rng(seed); recs = []
    for _ in range(draws):
        yn = y * (1 + rel_noise * rng.standard_normal(y.size))
        det, _ = online_detect(x, yn, a0, a2, sign=sign)
        recs.append(latency_record(x, st, det, a1, kink_x))
    out = dict(rel_noise=rel_noise, draws=draws)
    for rule in ("z3", "z3f3"):
        dd = [r[rule] for r in recs if r[rule]["detected"]]
        out[rule] = dict(n_detected=len(dd), frac_before_peak=float(np.mean([r["before_peak"] for r in dd])) if dd else None,
                         w_minus_peak_median=float(np.median([r["w_minus_peak"] for r in dd])) if dd else None, w_minus_kink_median=float(np.median([r["w_minus_kink"] for r in dd])) if dd and kink_x is not None else None,
                         steps_minus_peak_median=float(np.median([r["steps_minus_peak"] for r in dd])) if dd else None,
                         false_early=int(sum(1 for r in dd if kink_x is not None and r["w"] < kink_x - 0.05)))
    return out


def reading_series(S, name):
    """The reading's checkpoint series and the sign of its expected slope change at the first kink (a fall: -1; sigma on the diagonal rises)."""
    y = S.get(name) if name not in ("sigma", "lin", "dEh", "flips") else S.get(name)
    return None if y is None else np.asarray(y, dtype=float)


def row_detector_summary(d, noise_levels=(0.01, 0.003, 0.001), draws=6):
    """Every reading of one row: the offline kink in the first window, the online latency at the recorded precision, the noise at the init and at the
    peak, the second feature; the identity check; the bank energy recomputed from the histograms."""
    S, M, cfg = row_series(d)
    win, rs = first_window_indices(d, S)
    out = dict(id=d.name, n_v=cfg["n_v"], nh=cfg["nh"], N=cfg["N"], seed=cfg["seed"], ratio=cfg["nh"] / cfg["n_v"], steps=int(S["step"][-1]), n_chi=int(S["step"].size),
               identity_err_max=float(np.nanmax(S["det_identity_err"])) if "det_identity_err" in S else None, readings={})
    if win is None:
        out["status"] = "no window"; return out
    a0, a1, a2 = win; x = S["w1"]; st = S["step"]
    out["window"] = dict(a0=a0, a1=a1, a2=a2, step=[int(st[a0]), int(st[a1]), int(st[a2])], w=[float(x[a0]), float(x[a1]), float(x[a2])], chi_peak_w=float(x[a1]))
    sig_fit = offline_kink(x, S["sigma"] / S["sigma"][0], a0, a1, a2); kink_sigma = sig_fit["breakpoint"] if sig_fit else None
    diag = abs(cfg["nh"] - cfg["n_v"]) < 1
    for name in ROW_READINGS:
        y = S.get(name)
        if y is None:
            continue
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all() or y[0] == 0:
            continue
        y = y / y[0]
        rec = dict(fit=offline_kink(x, y, a0, a1, a2))
        if rec["fit"]:
            rec["fit"]["kink_minus_sigma_kink"] = (rec["fit"]["breakpoint"] - kink_sigma) if kink_sigma is not None else None
        sign = -1 if (rec["fit"] and rec["fit"]["slope_change"] < 0) else (1 if rec["fit"] else None)
        det, zs = online_detect(x, y, a0, a2, sign=sign)
        rec["online"] = latency_record(x, st, det, a1, rec["fit"]["breakpoint"] if rec["fit"] else None)
        rec["online"]["z_at_peak"] = next((z for t, z, b, fc in zs if t == a1), None); rec["online"]["factor_at_peak"] = next((fc for t, z, b, fc in zs if t == a1), None)
        # the noise of the per-sweep reading at the init and at the peak (the chip's one-chain precision)
        if name in ("flips", "q", "q_h", "q_v", "u", "ebank", "ebank_h", "ebank_v"):
            key = "flips" if name == "flips" else name
            if f"det_{key}_rel_sd_sweep" in S:
                rec["noise"] = {where: dict(rel_sd_sweep=float(S[f"det_{key}_rel_sd_sweep"][i]), tau=float(S[f"det_{key}_tau"][i]), sweeps_1pct=float(S[f"det_{key}_sweeps_1pct"][i]),
                                            mean=float(S[f"det_{key}_mean"][i]), se_checkpoint_rel=float(S[f"det_{key}_se"][i] / abs(S[f"det_{key}_mean"][i])) if S[f"det_{key}_mean"][i] else None)
                                for where, i in (("init", 0), ("peak", a1))}
        elif name in ("sigma", "lin") and "det_sigma_raw_rel_sd_sweep" in S:
            key = "sigma_raw" if name == "sigma" else "lin_raw"
            rec["noise"] = {where: dict(rel_sd_sweep=float(S[f"det_{key}_rel_sd_sweep"][i]), tau=float(S[f"det_{key}_tau"][i]), sweeps_1pct=float(S[f"det_{key}_sweeps_1pct"][i]),
                                        se_checkpoint_rel=float(S["sigma_se"][i] / abs(S["sigma"][i])) if name == "sigma" else None) for where, i in (("init", 0), ("peak", a1))}
        if name in CHIP_READINGS and rec["fit"]:
            rec["noisy"] = [noisy_latencies(x, st, y, a0, a1, a2, rec["fit"]["breakpoint"], r, draws, 11 + int(100 * r * 1000), sign) for r in noise_levels]
        out["readings"][name] = rec
    # the unsigned over the signed, the per-layer heat shares, the diagonal's zero
    if S.get("q") is not None and S.get("u") is not None:
        out["u_over_q_init"] = float(S["u"][0] / S["q"][0]) if S["q"][0] else None
        out["u_v_over_q_v_init"] = float(S["det_u_v_mean"][0] / S["q_v"][0]) if S.get("q_v") is not None and S["q_v"][0] else None
        out["u_h_over_q_h_init"] = float(S["det_u_h_mean"][0] / S["q_h"][0]) if S.get("q_h") is not None and S["q_h"][0] else None
        out["q_h_over_q_init"] = float(S["q_h"][0] / S["q"][0]) if S["q"][0] else None
        out["q_per_spin_init"] = float(S["q"][0] / cfg["n_v"] / 1.0 / (cfg["n_v"] + cfg["nh"]) * cfg["n_v"])
        out["q_h_per_spin_init"] = float(S["q_h"][0] / (cfg["n_v"] + cfg["nh"])); out["q_v_per_spin_init"] = float(S["q_v"][0] / (cfg["n_v"] + cfg["nh"]))
        out["lin_over_L1q_init"] = float(S["lin"][0] * (cfg["n_v"] + cfg["nh"]) / (L1 * S["q"][0])) if S["q"][0] else None
    out["diagonal"] = diag
    # the second feature on each reading (the dissip-theory reader's window)
    row_like = dict(first=dict(chi_peak_step=int(st[a1])), departures=rs.get("departures", {}))
    sec = TR.second_reader(S, cfg["n_v"], cfg["nh"], row_like)
    out["second"] = dict(status=sec.get("status"))
    if sec.get("status") == "ok":
        i_sat, j_end = sec["i_sat"], sec["i_sat"] + sec["n_points"] - 1; sel = slice(i_sat, j_end + 1)
        out["second"].update(chi2_peak_w2=sec["chi2_peak_w2"], w2_onset_pred=sec["w2_onset_pred"], peak_at_end=sec["peak_at_end"], window_steps=sec["window_steps"], readings={})
        for name in ROW_READINGS:
            y = S.get(name)
            if y is None:
                continue
            y = np.asarray(y, dtype=float); y = y / y[0] if y[0] else y
            f = two_segment_fit(S["w2"][sel], y[sel])
            if f:
                first = out["readings"].get(name, {}).get("fit") or {}
                f.update(kink_minus_peak=f["breakpoint"] - sec["chi2_peak_w2"], kink_minus_onset_pred=f["breakpoint"] - sec["w2_onset_pred"],
                         same_sign_as_first=bool(np.sign(f["slope_change"]) == np.sign(first.get("slope_change", 0))) if first else None, after_more_negative=bool(f["slope_after"] < f["slope_before"]))
            out["second"]["readings"][name] = f
    # the bank energy from the histograms against the recorded per-sweep mean (the curve used in the run)
    p = d / "det.npz"
    if p.exists() and S.get("ebank") is not None:
        z = np.load(p); curve = load_curve(); errs = []
        for i in range(min(3, z["steps"].size)):
            h = {k: z[k][i] for k in ("h_flip", "h_hold", "v_flip", "v_hold")}
            e, parts = bank_energy_from_hist(h, int(z["n_sweeps"][i]), int(z["chains"][i]), curve, sigma_t_of(cfg["n_v"], cfg["nh"]))
            errs.append(abs(e - S["ebank"][i]) / S["ebank"][i])
        out["ebank_hist_vs_sweep_rel"] = float(max(errs))
        # the field distribution: median |z| per layer at the init and at the peak (volts)
        centres = np.concatenate([[LOG_EDGES[0] - 0.05], LOG_EDGES[:-1] + 0.05, [LOG_EDGES[-1] + 0.05]])
        sth, stv = sigma_t_of(cfg["n_v"], cfg["nh"]); out["z_median_V"] = {}
        for where, i in (("init", 0), ("peak", a1), ("end", z["steps"].size - 1)):
            rec = {}
            for layer, stt in (("h", sth), ("v", stv)):
                c = z[f"{layer}_flip"][i] + z[f"{layer}_hold"][i]; cum = np.cumsum(c) / c.sum()
                rec[layer] = float(10 ** centres[int(np.searchsorted(cum, 0.5))] * stt); rec[f"{layer}_flip_frac"] = float(z[f"{layer}_flip"][i].sum() / c.sum())
            out["z_median_V"][where] = rec
    out["_series"] = {k: (np.asarray(S[k]).tolist() if S.get(k) is not None else None) for k in ("step", "w1", "w2", "chi1", "chi2", "sigma", "lin", "flips", "q", "q_h", "q_v", "u", "ebank", "m1", "m1h", "m2", "m2h", "chi_within_u1")}
    return out


def landed_row_summary(d, draws=6):
    """The mean-level readings on a landed row (no det columns): sigma, lin, dEh, flips with the offline kink and the online latency."""
    S, M, cfg = D.series_of(d)
    win, rs = first_window_indices(d, S)
    out = dict(id=d.name, root=str(d.parent.parent), n_v=cfg["n_v"], nh=cfg["nh"], N=cfg["N"], seed=cfg["seed"], ratio=cfg["nh"] / cfg["n_v"], readings={})
    if win is None:
        out["status"] = "no window"; return out
    a0, a1, a2 = win; x = S["w1"]; st = S["step"]
    sig_fit = offline_kink(x, S["sigma"] / S["sigma"][0], a0, a1, a2); kink_sigma = sig_fit["breakpoint"] if sig_fit else None
    out["window"] = dict(chi_peak_w=float(x[a1]), step=[int(st[a0]), int(st[a1]), int(st[a2])])
    for name in ("sigma", "lin", "dEh", "flips"):
        y = S.get(name)
        if y is None:
            continue
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all() or y[0] == 0:
            continue
        y = y / y[0]
        rec = dict(fit=offline_kink(x, y, a0, a1, a2))
        if rec["fit"]:
            rec["fit"]["kink_minus_sigma_kink"] = (rec["fit"]["breakpoint"] - kink_sigma) if kink_sigma is not None else None
        sign = -1 if (rec["fit"] and rec["fit"]["slope_change"] < 0) else (1 if rec["fit"] else None)
        det, zs = online_detect(x, y, a0, a2, sign=sign)
        rec["online"] = latency_record(x, st, det, a1, rec["fit"]["breakpoint"] if rec["fit"] else None)
        out["readings"][name] = rec
    return out


def landed_dirs():
    """The landed control rows: main's non-equilibrium rows at the N 200 and N 500 shapes and the dissipation task's paper rows at the N 400 shapes."""
    dirs = []
    for shape in D.PART3_MAIN_SHAPES:
        ds, nh = NQ.SHAPES[shape]
        dirs += [d for d in sorted((D.NONEQ_ROOT / "runs").glob(f"{ds}_paper_nh{nh}_s*")) if (d / "log.txt").exists() and "done" in open(d / "log.txt").read()]
    for shape in D.PART3_NEW_SHAPES:
        ds, nh = D.SHAPES[shape]
        dirs += [d for d in sorted((DISS_ROOT / "runs").glob(f"{ds}_paper_nh{nh}_s*")) if (d / "log.txt").exists() and "done" in open(d / "log.txt").read()]
    return dirs


def detector_rows():
    return [d for d in sorted((ROOT / "runs").glob("*/metrics.csv")) if "smoke" not in d.parent.name and "bench" not in d.parent.name and (d.parent / "log.txt").exists() and "done" in open(d.parent / "log.txt").read()]


def part3_files(kind="static"):
    return sorted(p for p in (ROOT / kind).glob(f"{kind}_*_s*.json") if ".partial" not in p.name)


def part3_file_summary(rec):
    """One static file: Q / Q_0 against w_eff (Q = fluct_v - fluct_h, Q_0 at the init), the first-order and full mean-field forms on the measured
    magnetizations with the per-layer V0 from the init, the per-layer fluctuation heats over their paramagnetic values, chi and chi_within per
    layer, the dip below each form, its position and width, the before-slope, the flips."""
    rows = sorted(rec["rows"], key=lambda r: r["weff"]); nv, nh = rec["n_v"], rec["n_h"]
    init = next(r for r in rows if r["w_target"] == 0.0)
    V0_h, V0_v = init["var_ah"], init["var_av"]; P_v0, P_h0 = init["fluct_v"], init["fluct_h"]; Q0 = P_v0 - P_h0
    w = np.array([r["weff"] for r in rows]); mv = np.array([r["m_v"] for r in rows]); mh = np.array([r["m_h"] for r in rows])
    Q = np.array([r["fluct_v"] - r["fluct_h"] for r in rows]); Qse = np.sqrt(np.array([r["fluct_v_se"] ** 2 + r["fluct_h_se"] ** 2 for r in rows]))
    lin = np.array([r["sigma_lin"] for r in rows]); sig = np.array([r["sigma"] for r in rows])
    phv = np.array([r["fluct_v"] for r in rows]) / P_v0; phh = np.array([r["fluct_h"] for r in rows]) / P_h0
    chiw_v = np.array([r["chi_within_v"] for r in rows]); chiw_h = np.array([r["chi_within_h"] for r in rows]); chi_v = np.array([r["chi_v"] for r in rows]); chiabs_v = np.array([r["chiabs_v"] for r in rows])
    flips = np.array([r["flips"] for r in rows]); e = mv * mh; f = (nv * mv ** 2 + nh * mh ** 2) / (nv + nh)
    diag = nv == nh
    out = dict(n_v=nv, n_h=nh, seed=rec["seed"], N=math.sqrt(nv * nh), V0_v=V0_v, V0_h=V0_h, Q0=Q0, P_v0=P_v0, P_h0=P_h0, diagonal=bool(diag),
               series=dict(w=w.tolist(), m_v=mv.tolist(), m_h=mh.tolist(), e=e.tolist(), f=f.tolist(), Q_over_Q0=(Q / Q0).tolist() if not diag else None, Q_se_over_Q0=(Qse / abs(Q0)).tolist() if not diag else None,
                           lin_over_init=(lin / lin[0]).tolist() if lin[0] else None, phi_v=phv.tolist(), phi_h=phh.tolist(), chi_within_v=chiw_v.tolist(), chi_within_h=chiw_h.tolist(), chi_v=chi_v.tolist(), chiabs_v=chiabs_v.tolist(),
                           flips_over_init=(flips / flips[0]).tolist(), sigma=sig.tolist()))
    # the mean-field forms on the measured magnetizations (first mode only; the scan has one planted mode)
    mv2 = mv[:, None]; mh2 = mh[:, None]
    phv_mf = T.phi_layer(mv2, mh2, V0_v); phh_mf = T.phi_layer(mh2, mv2, V0_h)
    out["series"].update(phi_v_mf=phv_mf.tolist(), phi_h_mf=phh_mf.tolist(), flips_mf=T.flips_formula(mv2, mh2, nv, nh)[0].tolist())
    i_pk = int(np.argmax(chiw_v)); out["crit"] = dict(index=i_pk, w=float(w[i_pk]), chi_within_v=float(chiw_v[i_pk]), chi_within_h=float(chiw_h[i_pk]), chi_v=float(chi_v[i_pk]), chiabs_v=float(chiabs_v[i_pk]), m_v=float(mv[i_pk]), m_h=float(mh[i_pk]))
    # per-layer enhancement: measured Phi_L / P_L minus the mean-field form (negative = the critical dip)
    dv_ = phv - phv_mf; dh_ = phh - phh_mf
    out["series"].update(dip_phi_v=dv_.tolist(), dip_phi_h=dh_.tolist())
    out["layer_dip"] = dict(v=dict(depth=float(dv_.min()), w=float(w[int(np.argmin(dv_))]), at_crit=float(dv_[i_pk])), h=dict(depth=float(dh_.min()), w=float(w[int(np.argmin(dh_))]), at_crit=float(dh_[i_pk])))
    # the per-layer critical ENHANCEMENT: each layer's fluctuation heat rises above its mean-field form before the fall (Part X's enum rows saw it at
    # N 16); its maximum and position, and its value at the critical point
    out["layer_enh"] = dict(v=dict(height=float(dv_.max()), w=float(w[int(np.argmax(dv_))]), at_crit=float(dv_[i_pk])), h=dict(height=float(dh_.max()), w=float(w[int(np.argmax(dh_))]), at_crit=float(dh_[i_pk])))
    if not diag:
        Qmf_lin = T.heat_linear(mv2, mh2, nv, nh, V0_v=V0_v, V0_h=V0_h); Qmf_full = T.heat_formula(mv2, mh2, nv, nh, V0_v, V0_h)
        Qmf_crit = T.heat_formula(mv2, mh2, nv, nh, V0_v, V0_h, chi_within_v=chiw_v)
        q = Q / Q0; d_lin = q - Qmf_lin; d_full = q - Qmf_full; d_crit = q - Qmf_crit
        out["series"].update(Q_mf_linear=Qmf_lin.tolist(), Q_mf_full=Qmf_full.tolist(), Q_mf_crit=Qmf_crit.tolist(), dip_linear=d_lin.tolist(), dip_full=d_full.tolist(), dip_crit=d_crit.tolist())
        def dip_rec(dd):
            j = int(np.argmin(dd)); depth = float(dd[j])
            half = depth / 2; inside = np.where(dd <= half)[0]
            width = float(w[inside[-1]] - w[inside[0]]) if inside.size else float("nan")
            return dict(depth=depth, w=float(w[j]), index=j, at_crit=float(dd[i_pk]), half_width_w=width, se_at_min=float(Qse[j] / abs(Q0)))
        out["dip"] = dict(linear=dip_rec(d_lin), full=dip_rec(d_full), crit=dip_rec(d_crit))
        # the before-slope of Q / Q_0 against w_eff on the points below the critical point (w < w_crit - 0.01), and the after-slope above the peak plus 0.04
        sel_b = (w > 0.9) & (w < w[i_pk] - 0.01); sel_a = w > w[i_pk] + 0.04
        for tag, sel in (("before", sel_b), ("after", sel_a)):
            if sel.sum() >= 3:
                c = np.polyfit(w[sel], q[sel], 1); out[f"slope_{tag}"] = float(c[0]); out[f"n_{tag}"] = int(sel.sum())
        # the mean-field check away from the critical point
        far = (w < 0.98) | (w > w[i_pk] + 0.06)
        out["mf_check"] = dict(max_abs_dip_full_far=float(np.max(np.abs(d_full[far]))) if far.any() else None, max_abs_dip_linear_far=float(np.max(np.abs(d_lin[far]))) if far.any() else None, n_far=int(far.sum()))
        out["beta_lin"] = dict(h=init["beta_lin_h"], v=init["beta_lin_v"]); out["lin_identity"] = float(np.max(np.abs(lin - (init["beta_lin_v"] - init["beta_lin_h"]) * Q) / np.max(np.abs(lin))))
    # the per-sweep noise of each reading at the init and at the critical point (for the N 1000 noise table and the Part 3 sizes)
    out["noise"] = {where: {k: dict(rel_sd_sweep=rows[i]["stats"][k]["rel_sd_sweep"], tau=rows[i]["stats"][k]["tau"], sweeps_1pct=rows[i]["stats"][k]["sweeps_1pct"], mean=rows[i]["stats"][k]["mean"])
                            for k in ("flips", "q", "q_h", "q_v", "u", "sigma_raw", "lin_raw") + (("ebank",) if "ebank" in rows[i]["stats"] else ())} for where, i in (("init", 0), ("crit", i_pk))}
    return out


def power_fit(N, y):
    N = np.asarray(N, float); y = np.asarray(y, float); ok = (y > 0) & np.isfinite(y)
    if ok.sum() < 2:
        return dict(b=None)
    A = np.vstack([np.log(N[ok]), np.ones(ok.sum())]).T; c, res, *_ = np.linalg.lstsq(A, np.log(y[ok]), rcond=None)
    dof = ok.sum() - 2; s2 = float(res[0] / dof) if dof > 0 and res.size else float("nan")
    cov = s2 * np.linalg.inv(A.T @ A) if dof > 0 else np.full((2, 2), np.nan)
    return dict(b=float(-c[0]), b_se=float(math.sqrt(max(cov[0, 0], 0))) if dof > 0 else None, A=float(math.exp(c[1])), n=int(ok.sum()))


def cmd_analyze(a):
    torch.set_num_threads(1)
    an = dict(at=utcnow(), rows={}, landed={}, part3={}, noise1000={})
    for d in detector_rows():
        t0 = time.time(); r = row_detector_summary(d.parent); an["rows"][d.parent.name] = r
        print(d.parent.name, "readings", list(r["readings"]), f"{time.time() - t0:.0f}s", flush=True)
    for d in landed_dirs():
        an["landed"][d.name] = landed_row_summary(d)
    for p in part3_files("static"):
        rec = jload(p); an["part3"][p.stem] = part3_file_summary(rec)
    for p in part3_files("noise"):
        rec = jload(p); rows = sorted(rec["rows"], key=lambda r: r["weff"])
        an["noise1000"][p.stem] = dict(n_v=rec["n_v"], n_h=rec["n_h"], points=[dict(w_target=r["w_target"], weff=r["weff"], m_v=r["m_v"], stats={k: r["stats"][k] for k in r["stats"]}) for r in rows])
    # groups: per shape over seeds
    groups = {}
    for k, r in an["rows"].items():
        if "window" not in r:
            continue
        g = groups.setdefault((r["n_v"], r["nh"]), dict(n_v=r["n_v"], nh=r["nh"], N=r["N"], rows=[]))
        g["rows"].append(k)
    gs = {}
    for key, g in groups.items():
        rows = [an["rows"][k] for k in g["rows"]]; rec = dict(n_v=g["n_v"], nh=g["nh"], N=g["N"], n=len(rows), readings={})
        for name in ROW_READINGS:
            fits = [r["readings"][name]["fit"] for r in rows if r["readings"].get(name, {}).get("fit")]
            if not fits:
                continue
            onl = [r["readings"][name]["online"] for r in rows if r["readings"].get(name)]
            stat = lambda key_: T.gstats([f[key_] for f in fits if f.get(key_) is not None])
            rr = dict(n=len(fits), kink_minus_peak=stat("kink_minus_peak"), kink_minus_sigma_kink=stat("kink_minus_sigma_kink"), rel_fall=stat("rel_fall_init_to_peak"), slope_before_rel=stat("slope_before_rel"),
                      slope_after_rel=stat("slope_after_rel"), slope_factor=stat("slope_factor"), z=stat("z_change"), n_fall=int(sum(1 for f in fits if f["slope_change"] < 0)), online={})
            for rule in ("z3", "z3f3"):
                oo = [o[rule] for o in onl if o.get(rule)]
                rr["online"][rule] = dict(detected=int(sum(1 for o in oo if o.get("detected"))), before_peak=int(sum(1 for o in oo if o.get("detected") and o.get("before_peak"))),
                                          in_rounding=int(sum(1 for o in oo if o.get("detected") and o.get("in_rounding"))),
                                          w_minus_peak=T.gstats([o["w_minus_peak"] for o in oo if o.get("detected")]), w_minus_kink=T.gstats([o["w_minus_kink"] for o in oo if o.get("detected") and o.get("w_minus_kink") is not None]),
                                          steps_minus_peak=T.gstats([o["steps_minus_peak"] for o in oo if o.get("detected")]))
            noise = [r["readings"][name].get("noise") for r in rows if r["readings"].get(name, {}).get("noise")]
            if noise:
                rr["noise"] = {where: {k: T.gstats([n_[where][k] for n_ in noise if n_[where].get(k) is not None]) for k in ("rel_sd_sweep", "tau", "sweeps_1pct", "se_checkpoint_rel")} for where in ("init", "peak")}
            noisy = [r["readings"][name].get("noisy") for r in rows if r["readings"].get(name, {}).get("noisy")]
            if noisy:
                rr["noisy"] = []
                for j in range(len(noisy[0])):
                    lv = [n_[j] for n_ in noisy]; rec_ = dict(rel_noise=lv[0]["rel_noise"], n_total=sum(l["draws"] for l in lv))
                    for rule in ("z3", "z3f3"):
                        lr = [l[rule] for l in lv]
                        rec_[rule] = dict(n_detected=sum(l["n_detected"] for l in lr), frac_before_peak=float(np.mean([l["frac_before_peak"] for l in lr if l["frac_before_peak"] is not None])) if any(l["frac_before_peak"] is not None for l in lr) else None,
                                          w_minus_peak_median=T.gstats([l["w_minus_peak_median"] for l in lr if l["w_minus_peak_median"] is not None]), w_minus_kink_median=T.gstats([l["w_minus_kink_median"] for l in lr if l.get("w_minus_kink_median") is not None]),
                                          steps_minus_peak_median=T.gstats([l["steps_minus_peak_median"] for l in lr if l.get("steps_minus_peak_median") is not None]), false_early=sum(l["false_early"] for l in lr))
                    rr["noisy"].append(rec_)
            sec = [r["second"]["readings"].get(name) for r in rows if r.get("second", {}).get("status") == "ok" and not r["second"].get("peak_at_end")]
            sec = [s_ for s_ in sec if s_]
            if sec:
                rr["second"] = dict(n=len(sec), same_sign=int(sum(1 for s_ in sec if s_.get("same_sign_as_first"))), z_abs=T.gstats([abs(s_["z_change"]) for s_ in sec]), kink_minus_peak=T.gstats([s_["kink_minus_peak"] for s_ in sec]),
                                    kink_minus_onset_pred=T.gstats([s_["kink_minus_onset_pred"] for s_ in sec]))
            rec["readings"][name] = rr
        rec["u_over_q_init"] = T.gstats([r["u_over_q_init"] for r in rows if r.get("u_over_q_init")]); rec["u_v_over_q_v_init"] = T.gstats([r["u_v_over_q_v_init"] for r in rows if r.get("u_v_over_q_v_init")]); rec["u_h_over_q_h_init"] = T.gstats([r["u_h_over_q_h_init"] for r in rows if r.get("u_h_over_q_h_init")]); rec["q_h_over_q_init"] = T.gstats([r["q_h_over_q_init"] for r in rows if r.get("q_h_over_q_init") is not None])
        rec["q_h_per_spin_init"] = T.gstats([r["q_h_per_spin_init"] for r in rows if r.get("q_h_per_spin_init") is not None]); rec["q_v_per_spin_init"] = T.gstats([r["q_v_per_spin_init"] for r in rows if r.get("q_v_per_spin_init") is not None])
        rec["identity_err_max"] = max(r["identity_err_max"] for r in rows if r.get("identity_err_max") is not None) if any(r.get("identity_err_max") is not None for r in rows) else None
        rec["ebank_hist_vs_sweep_rel"] = max((r["ebank_hist_vs_sweep_rel"] for r in rows if r.get("ebank_hist_vs_sweep_rel") is not None), default=None)
        rec["z_median_V"] = rows[0].get("z_median_V")
        gs[f"{g['n_v']}_{g['nh']}"] = rec
    an["groups"] = gs
    # landed groups (mean-level readings, 5 seeds)
    lg = {}
    for k, r in an["landed"].items():
        if "window" not in r:
            continue
        g = lg.setdefault(f"{r['n_v']}_{r['nh']}", dict(n_v=r["n_v"], nh=r["nh"], N=r["N"], rows=[]))
        g["rows"].append(r)
    for key, g in lg.items():
        rec = dict(n_v=g["n_v"], nh=g["nh"], N=g["N"], n=len(g["rows"]), readings={})
        for name in ("sigma", "lin", "dEh", "flips"):
            fits = [r["readings"][name]["fit"] for r in g["rows"] if r["readings"].get(name, {}).get("fit")]
            if not fits:
                continue
            onl = [r["readings"][name]["online"] for r in g["rows"] if r["readings"].get(name)]
            stat = lambda key_: T.gstats([f[key_] for f in fits if f.get(key_) is not None])
            rr = dict(n=len(fits), kink_minus_peak=stat("kink_minus_peak"), kink_minus_sigma_kink=stat("kink_minus_sigma_kink"), rel_fall=stat("rel_fall_init_to_peak"),
                      slope_before_rel=stat("slope_before_rel"), slope_after_rel=stat("slope_after_rel"), slope_factor=stat("slope_factor"), z=stat("z_change"), n_fall=int(sum(1 for f in fits if f["slope_change"] < 0)), online={})
            for rule in ("z3", "z3f3"):
                oo = [o[rule] for o in onl if o.get(rule)]
                rr["online"][rule] = dict(detected=int(sum(1 for o in oo if o.get("detected"))), before_peak=int(sum(1 for o in oo if o.get("detected") and o.get("before_peak"))),
                                          w_minus_peak=T.gstats([o["w_minus_peak"] for o in oo if o.get("detected")]), w_minus_kink=T.gstats([o["w_minus_kink"] for o in oo if o.get("detected") and o.get("w_minus_kink") is not None]))
            rec["readings"][name] = rr
        g.pop("rows"); lg[key] = rec
    an["landed_groups"] = lg
    # Part 3 groups: per shape family over N, the dip's size law
    p3 = {}
    for k, r in an["part3"].items():
        fam = "diag" if r["diagonal"] else ("r4_vlarge" if r["n_v"] > r["n_h"] else "r4_hlarge")
        p3.setdefault(fam, []).append(r)
    p3g = {}
    for fam, rs_ in p3.items():
        byN = {}
        for r in rs_:
            byN.setdefault(round(r["N"]), []).append(r)
        rows_ = []
        for N, lst in sorted(byN.items()):
            rec = dict(N=N, n_v=lst[0]["n_v"], n_h=lst[0]["n_h"], n=len(lst), crit_w=T.gstats([r["crit"]["w"] for r in lst]), chi_within_v_peak=T.gstats([r["crit"]["chi_within_v"] for r in lst]),
                       chi_within_h_peak=T.gstats([r["crit"]["chi_within_h"] for r in lst]), chi_v_peak=T.gstats([r["crit"]["chi_v"] for r in lst]),
                       layer_dip_v=T.gstats([r["layer_dip"]["v"]["depth"] for r in lst]), layer_dip_h=T.gstats([r["layer_dip"]["h"]["depth"] for r in lst]),
                       layer_enh_v=T.gstats([r["layer_enh"]["v"]["height"] for r in lst]), layer_enh_h=T.gstats([r["layer_enh"]["h"]["height"] for r in lst]),
                       layer_enh_v_w=T.gstats([r["layer_enh"]["v"]["w"] for r in lst]), layer_enh_h_w=T.gstats([r["layer_enh"]["h"]["w"] for r in lst]))
            if not lst[0]["diagonal"]:
                for form in ("linear", "full", "crit"):
                    rec[f"dip_{form}"] = T.gstats([r["dip"][form]["depth"] for r in lst]); rec[f"dip_{form}_w"] = T.gstats([r["dip"][form]["w"] for r in lst]); rec[f"dip_{form}_half_width"] = T.gstats([r["dip"][form]["half_width_w"] for r in lst])
                rec["slope_before"] = T.gstats([r["slope_before"] for r in lst if r.get("slope_before") is not None]); rec["slope_after"] = T.gstats([r["slope_after"] for r in lst if r.get("slope_after") is not None])
                rec["mf_far_full"] = T.gstats([r["mf_check"]["max_abs_dip_full_far"] for r in lst if r["mf_check"]["max_abs_dip_full_far"] is not None])
                rec["lin_identity"] = max(r["lin_identity"] for r in lst)
            rows_.append(rec)
        g = dict(rows=rows_)
        Ns = [r["N"] for r in rows_]
        if not rs_[0]["diagonal"] and len(rows_) >= 2:
            for form in ("linear", "full"):
                g[f"fit_dip_{form}"] = power_fit(Ns, [-r[f"dip_{form}"]["mean"] for r in rows_])
                g[f"fit_dip_{form}_width"] = power_fit(Ns, [r[f"dip_{form}_half_width"]["mean"] for r in rows_])
            g["fit_slope_before"] = power_fit(Ns, [-r["slope_before"]["mean"] for r in rows_ if r["slope_before"].get("mean") is not None])
            g["fit_crit_w_minus_1"] = power_fit(Ns, [r["crit_w"]["mean"] - 1.0 for r in rows_])
        if len(rows_) >= 2:
            g["fit_layer_enh_v"] = power_fit(Ns, [r["layer_enh_v"]["mean"] for r in rows_]); g["fit_layer_enh_h"] = power_fit(Ns, [r["layer_enh_h"]["mean"] for r in rows_])
            g["fit_chi_within_v_peak"] = power_fit(Ns, [r["chi_within_v_peak"]["mean"] for r in rows_]); g["fit_chi_v_peak"] = power_fit(Ns, [r["chi_v_peak"]["mean"] for r in rows_])
            if not rs_[0]["diagonal"]:
                g["fit_dip_crit_residual"] = power_fit(Ns, [-r["dip_crit"]["mean"] for r in rows_])
        p3g[fam] = g
    an["part3_groups"] = p3g
    jdump(an, ROOT / "analysis.json"); print("wrote", ROOT / "analysis.json")


# ---------------------------------------------------------------------------------------------------------------------
# tables and figures
# ---------------------------------------------------------------------------------------------------------------------
def f3(x, fmt="{:.3g}"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    return fmt.format(x)


def gs(g, key="mean", fmt="{:.3g}"):
    if not g:
        return "-"
    if key == "range":
        return f"{f3(g['mean'], fmt)} ({f3(g['min'], fmt)} to {f3(g['max'], fmt)})"
    return f3(g.get(key), fmt)


READ_LABEL = dict(sigma="(c) sigma, full entropy production", lin="sigma_lin (the heat flow)", dEh="<Delta E_h> (the hidden half step's heat)", flips="(a) flip counter", q="(b) flip-weighted input, signed (= sigma_lin / L1)",
                  q_h="(b) hidden layer alone", q_v="(b) visible layer alone", u="(b') flip-weighted |input|, unsigned", ebank="(d) comparator bank supply energy", ebank_h="(d) hidden bank", ebank_v="(d) visible bank")


def cmd_tables(a):
    an = jload(ROOT / "analysis.json"); L = []
    L.append("# Tables (task clln-e4-rkm-detector)\n\nEvery number from `analysis.json` (rows under `runs/`, the landed rows read from `results/e4_rkm_dissipation` and `results/e4_rkm_noneq`, the static files under `static/` and `noise/`, the comparator curve `comparator_curve.json`).\n")
    L.append("## Part 1 a: the first kink per reading and shape (3 seeds; the two-segment fit in the dissipation scout's window; breakpoints in w_eff; slopes relative to the reading's init value per unit w_eff; the relative fall from the init to the first chi peak; z the slope change over its standard error; 'online' the two-segment online fit at the recorded precision: detected rows, rows detected before the chi peak, the detection point minus the chi peak and minus the reading's own kink in w_eff)\n")
    L.append("| (N_v, N_h) | reading | n | kink minus chi peak | kink minus sigma's kink | relative fall init to peak | slope before | slope after | factor | z | falls | z3 rule: detected, before peak, in the rounding, detection minus peak | z3f3 rule: detected, before peak, in the rounding, detection minus peak, minus kink, in updates |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, g in sorted(an["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        for name in ROW_READINGS:
            r = g["readings"].get(name)
            if not r:
                continue
            o1, o2 = r["online"]["z3"], r["online"]["z3f3"]
            L.append(f"| ({g['n_v']}, {g['nh']}) | {READ_LABEL.get(name, name)} | {r['n']} | {gs(r['kink_minus_peak'], 'range')} | {gs(r['kink_minus_sigma_kink'], 'range')} | {gs(r['rel_fall'], 'range')} | {gs(r['slope_before_rel'])} | {gs(r['slope_after_rel'])} | {gs(r['slope_factor'])} | {gs(r['z'])} | {r['n_fall']} | {o1['detected']}, {o1['before_peak']}, {o1['in_rounding']}, {gs(o1['w_minus_peak'], 'range')} | {o2['detected']}, {o2['before_peak']}, {o2['in_rounding']}, {gs(o2['w_minus_peak'], 'range')}, {gs(o2['w_minus_kink'], 'range')}, {gs(o2['steps_minus_peak'], 'mean', '{:.0f}')} |")
    L.append("\n## Part 1 b: the per-sweep noise of each reading on ONE chain (the relative standard deviation per sweep, the integrated autocorrelation time in sweeps, the sweeps per reading for a 1 percent relative error, the recorded per-checkpoint relative standard error at 128 chains x 225 sweeps), at the init and at the first chi peak\n")
    L.append("| (N_v, N_h) | reading | rel sd per sweep, init | tau, init | sweeps for 1 percent, init | per-checkpoint rel se, init | rel sd per sweep, peak | sweeps for 1 percent, peak |")
    L.append("|---|---|---|---|---|---|---|---|")
    for key, g in sorted(an["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        for name in ("flips", "q", "q_h", "u", "ebank", "sigma"):
            r = g["readings"].get(name)
            if not r or not r.get("noise"):
                continue
            ni, npk = r["noise"]["init"], r["noise"]["peak"]
            L.append(f"| ({g['n_v']}, {g['nh']}) | {READ_LABEL.get(name, name)} | {gs(ni['rel_sd_sweep'])} | {gs(ni['tau'])} | {gs(ni['sweeps_1pct'], 'mean', '{:.0f}')} | {gs(ni['se_checkpoint_rel'], 'mean', '{:.2g}')} | {gs(npk['rel_sd_sweep'])} | {gs(npk['sweeps_1pct'], 'mean', '{:.0f}')} |")
    if an.get("noise1000"):
        L.append("\nThe N 1000 static chains (`noise/`): rel sd per sweep and sweeps for 1 percent at the init and at w_eff 1.0 and 1.3.\n")
        L.append("| (N_v, N_h) | w_eff | m_v | flips: rel sd, sweeps 1pct | q: rel sd, sweeps 1pct | u: rel sd, sweeps 1pct | sigma: rel sd, sweeps 1pct | ebank: rel sd, sweeps 1pct |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k, rec in an["noise1000"].items():
            for pt in rec["points"]:
                s_ = pt["stats"]
                cell = lambda n: f"{f3(s_[n]['rel_sd_sweep'])}, {f3(s_[n]['sweeps_1pct'], '{:.0f}')}" if n in s_ else "-"
                L.append(f"| ({rec['n_v']}, {rec['n_h']}) | {pt['weff']:.3f} | {pt['m_v']:.3f} | {cell('flips')} | {cell('q')} | {cell('u')} | {cell('sigma_raw')} | {cell('ebank')} |")
    L.append("\n## Part 1 c: the online detection under a chip's noise (Gaussian noise of the stated relative size added per checkpoint to the recorded series, 6 draws per row, 3 rows per shape): detections, the fraction before the chi peak, the median detection point minus the peak, false early detections (more than 0.05 before the reading's kink)\n")
    L.append("| (N_v, N_h) | reading | rel noise per checkpoint | z3: detected / total | before peak | detection minus peak (w_eff) | minus kink | in updates | in the rounding (more than 0.05 before the kink) | z3f3: detected / total | before peak | detection minus peak | minus kink | in updates | in the rounding |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, g in sorted(an["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        for name in CHIP_READINGS:
            r = g["readings"].get(name)
            if not r or not r.get("noisy"):
                continue
            for lv in r["noisy"]:
                a_, b_ = lv["z3"], lv["z3f3"]
                L.append(f"| ({g['n_v']}, {g['nh']}) | {READ_LABEL.get(name, name)} | {lv['rel_noise']:.3g} | {a_['n_detected']} / {lv['n_total']} | {f3(a_['frac_before_peak'], '{:.2f}')} | {gs(a_['w_minus_peak_median'], 'range')} | {gs(a_.get('w_minus_kink_median'), 'range')} | {gs(a_.get('steps_minus_peak_median'), 'mean', '{:.0f}')} | {a_['false_early']} | {b_['n_detected']} / {lv['n_total']} | {f3(b_['frac_before_peak'], '{:.2f}')} | {gs(b_['w_minus_peak_median'], 'range')} | {gs(b_.get('w_minus_kink_median'), 'range')} | {gs(b_.get('steps_minus_peak_median'), 'mean', '{:.0f}')} | {b_['false_early']} |")
    L.append("\n## Part 1 d: the second feature (the dissip-theory reader's window from the first mode's saturation to 1.5x past the chi_u2 peak; rows whose chi_u2 peak lies inside the budget): rows with a break of the first kink's sign, |z|, the breakpoint minus the chi_u2 peak and minus the predicted shifted onset\n")
    L.append("| (N_v, N_h) | reading | n | same sign | abs z | kink2 minus chi_u2 peak | kink2 minus predicted onset |")
    L.append("|---|---|---|---|---|---|---|")
    for key, g in sorted(an["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        for name in ROW_READINGS:
            r = g["readings"].get(name)
            if not r or not r.get("second"):
                continue
            s2 = r["second"]
            L.append(f"| ({g['n_v']}, {g['nh']}) | {READ_LABEL.get(name, name)} | {s2['n']} | {s2['same_sign']} | {gs(s2['z_abs'], 'range')} | {gs(s2['kink_minus_peak'], 'range')} | {gs(s2['kink_minus_onset_pred'], 'range')} |")
    L.append("\n## Part 1 e: the landed rows (5 seeds, the mean-level readings sigma, sigma_lin, the heat and the flips; `results/e4_rkm_dissipation/runs`, `results/e4_rkm_noneq/runs`)\n")
    L.append("| (N_v, N_h) | reading | n | kink minus chi peak | kink minus sigma's kink | relative fall | slope before | slope after | factor | z | falls | z3: detected, before peak, detection minus peak | z3f3: detected, before peak, detection minus peak |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for key, g in sorted(an["landed_groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        for name in ("sigma", "lin", "dEh", "flips"):
            r = g["readings"].get(name)
            if not r:
                continue
            o1, o2 = r["online"]["z3"], r["online"]["z3f3"]
            L.append(f"| ({g['n_v']}, {g['nh']}) | {READ_LABEL.get(name, name)} | {r['n']} | {gs(r['kink_minus_peak'], 'range')} | {gs(r['kink_minus_sigma_kink'], 'range')} | {gs(r['rel_fall'], 'range')} | {gs(r['slope_before_rel'])} | {gs(r['slope_after_rel'])} | {gs(r['slope_factor'])} | {gs(r['z'])} | {r['n_fall']} | {o1['detected']}, {o1['before_peak']}, {gs(o1['w_minus_peak'], 'range')} | {o2['detected']}, {o2['before_peak']}, {gs(o2['w_minus_peak'], 'range')} |")
    L.append("\n## Part 1 f: identities and shares per shape (the unsigned over the signed input at the init, the hidden layer's share of the signed input, the per-layer signed input per spin, the largest identity error |lin - L1 q| / max|lin| over the row, the bank energy from the histograms against the per-sweep record, the median comparator input |z| per layer in volts at the init, the peak and the end)\n")
    L.append("| (N_v, N_h) | u / q at init | q_h / q at init | q_h per spin, q_v per spin | identity err | bank hist vs sweep | median z_h, z_v (V) init | peak | end | flip fraction h, v at init |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for key, g in sorted(an["groups"].items(), key=lambda kv: (kv[1]["N"], kv[1]["n_v"])):
        zm = g.get("z_median_V") or {}
        cell = lambda w: f"{f3(zm[w]['h'], '{:.3f}')}, {f3(zm[w]['v'], '{:.3f}')}" if w in zm else "-"
        L.append(f"| ({g['n_v']}, {g['nh']}) | {gs(g['u_over_q_init'], 'range')} | {gs(g['q_h_over_q_init'], 'range')} | {gs(g['q_h_per_spin_init'])}, {gs(g['q_v_per_spin_init'])} | {f3(g['identity_err_max'], '{:.1e}')} | {f3(g['ebank_hist_vs_sweep_rel'], '{:.2g}')} | {cell('init')} | {cell('peak')} | {cell('end')} | {f3(zm.get('init', {}).get('h_flip_frac'), '{:.3f}')}, {f3(zm.get('init', {}).get('v_flip_frac'), '{:.3f}')} |")
    # Part 2
    cc = jload(ROOT / "comparator_curve.json")
    L.append("\n## Part 2: the StrongARM comparator's energy per decision against the input magnitude (PTM 65 nm, 1 V, 0.5 V common mode, 1 GHz, 10 fF loads; both polarities averaged, their difference under 0.01 fJ on every row; `comparator_curve.json`)\n")
    L.append("| |dv| (mV) | bare: E per decision (fJ) | bare: decision time (ps) | sr: E flip (fJ) | sr: E hold (fJ) | sr: flip minus hold (fJ) | sr: decision time (ps) |")
    L.append("|---|---|---|---|---|---|---|")
    rb = cc["variants"]["bare"]["rows"]; rs_ = cc["variants"]["sr"]["rows"]
    for m in sorted({r["dv_abs_V"] for r in rb}):
        eb = np.mean([r["E_decision_J"] for r in rb if r["dv_abs_V"] == m]) * 1e15; tb = np.mean([r["t_decision_s"] for r in rb if r["dv_abs_V"] == m]) * 1e12
        ef = np.mean([r["E_decision_J"] for r in rs_ if r["dv_abs_V"] == m and r["kind"] == "flip"]) * 1e15; eh = np.mean([r["E_decision_J"] for r in rs_ if r["dv_abs_V"] == m and r["kind"] == "hold"]) * 1e15
        ts = np.mean([r["t_decision_s"] for r in rs_ if r["dv_abs_V"] == m]) * 1e12
        L.append(f"| {m * 1e3:.2f} | {eb:.1f} | {tb:.0f} | {ef:.1f} | {eh:.1f} | {ef - eh:.1f} | {ts:.0f} |")
    # Part 3
    L.append("\n## Part 3: the critical enhancement (static scans, 128 chains x 300 sweeps, two realizations; Q = Phi_v - Phi_h the two layers' fluctuation heats, Q_0 at the init; the dip = the measured Q / Q_0 minus the mean-field form on the measured magnetizations at the same point, 'linear' the first-order law, 'full' Part X's full form; the critical point = the maximum of chi_within on the visible layer; the per-layer dip on Phi_L / P_L; the before-slope of Q / Q_0 against w_eff on the points below the critical point, the after-slope above the peak plus 0.04)\n")
    L.append("| family | N | (N_v, N_h) | n | critical w_eff | chi_within_v, chi_within_h at the peak | chi_v at the peak | dip of Q (linear form) | dip of Q (full form) | residual against the full form with the chi_within term | dip position w_eff | half width w_eff | layer enhancement v (height, w) | layer enhancement h (height, w) | slope before | slope after | full form far from the peak (max abs) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for fam, g in an["part3_groups"].items():
        for r in g["rows"]:
            L.append(f"| {fam} | {r['N']} | ({r['n_v']}, {r['n_h']}) | {r['n']} | {gs(r['crit_w'], 'range', '{:.3f}')} | {gs(r['chi_within_v_peak'])}, {gs(r['chi_within_h_peak'])} | {gs(r['chi_v_peak'])} | {gs(r.get('dip_linear'), 'range')} | {gs(r.get('dip_full'), 'range')} | {gs(r.get('dip_crit'), 'range')} | {gs(r.get('dip_full_w'), 'range', '{:.3f}')} | {gs(r.get('dip_full_half_width'), 'range')} | {gs(r['layer_enh_v'], 'range')}, {gs(r['layer_enh_v_w'], 'mean', '{:.3f}')} | {gs(r['layer_enh_h'], 'range')}, {gs(r['layer_enh_h_w'], 'mean', '{:.3f}')} | {gs(r.get('slope_before'), 'range')} | {gs(r.get('slope_after'), 'range')} | {gs(r.get('mf_far_full'), 'range')} |")
    L.append("\nSize laws (power fits y = A N^(-b) over the sizes present, b with its standard error from the fit over the per-N means):\n")
    L.append("| family | quantity | b | b se | A | n sizes |")
    L.append("|---|---|---|---|---|---|")
    for fam, g in an["part3_groups"].items():
        for k, v in g.items():
            if k.startswith("fit_") and v and v.get("b") is not None:
                L.append(f"| {fam} | {k[4:]} | {v['b']:.2f} | {f3(v.get('b_se'), '{:.2f}')} | {v['A']:.3g} | {v['n']} |")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("wrote", ROOT / "tables.md")


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    an = jload(ROOT / "analysis.json"); fd = ROOT / "figures"; fd.mkdir(exist_ok=True)
    # figure 1: the readings through training on one row per shape (seed 0), normalized to the init, against w_eff; the chi peak and the heat's kink marked
    rows = [r for r in an["rows"].values() if r.get("seed") == 0 and r.get("window")]
    rows.sort(key=lambda r: (r["N"], r["n_v"]))
    if rows:
        n = len(rows); fig, axes = plt.subplots(2, (n + 1) // 2, figsize=(4.2 * ((n + 1) // 2), 7), squeeze=False); axes = axes.ravel()
        for ax, r in zip(axes, rows):
            S = r["_series"]; w = np.array(S["w1"])
            for name, c in (("sigma", "k"), ("q", "tab:red"), ("flips", "tab:blue"), ("u", "tab:orange"), ("ebank", "tab:green")):
                y = S.get(name)
                if y is None:
                    continue
                y = np.array(y, float); ax.plot(w, y / y[0], color=c, lw=1.2, label=READ_LABEL[name].split(",")[0])
            ax.axvline(r["window"]["chi_peak_w"], color="gray", ls=":", lw=1, label="first chi peak")
            fs = r["readings"].get("sigma", {}).get("fit")
            if fs:
                ax.axvline(fs["breakpoint"], color="k", ls="--", lw=0.8, label="sigma's kink")
            ax.set_title(f"({r['n_v']}, {r['nh']}) seed 0", fontsize=9); ax.set_xlabel("w_eff along u1"); ax.set_ylabel("reading / init"); ax.grid(alpha=0.3)
        axes[0].legend(fontsize=7)
        for ax in axes[len(rows):]:
            ax.axis("off")
        fig.suptitle("The chip-measurable readings through training (per sweep, normalized to the init)", fontsize=10); fig.tight_layout(); fig.savefig(fd / "part1_readings.png", dpi=120); plt.close(fig)
    # figure 2: sweeps per reading for 1 percent against N for the readings
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, c, mk in (("flips", "tab:blue", "o"), ("q", "tab:red", "s"), ("u", "tab:orange", "^"), ("sigma", "k", "d"), ("ebank", "tab:green", "v")):
        xs, ys, ys2 = [], [], []
        for key, g in an["groups"].items():
            r = g["readings"].get(name, {}).get("noise")
            if r and r["init"].get("sweeps_1pct"):
                xs.append(g["n_v"] + g["nh"]); ys.append(r["init"]["sweeps_1pct"]["mean"]); ys2.append(r["init"]["rel_sd_sweep"]["mean"])
        for k, rec in an.get("noise1000", {}).items():
            pt = rec["points"][0]; kk = "sigma_raw" if name == "sigma" else name
            if kk in pt["stats"]:
                xs.append(rec["n_v"] + rec["n_h"]); ys.append(pt["stats"][kk]["sweeps_1pct"]); ys2.append(pt["stats"][kk]["rel_sd_sweep"])
        if xs:
            ax[0].loglog(xs, ys, mk, color=c, label=READ_LABEL[name].split(",")[0]); ax[1].loglog(xs, ys2, mk, color=c)
    ax[0].set_xlabel("N_v + N_h"); ax[0].set_ylabel("sweeps per reading for 1 percent (one chain)"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3, which="both")
    ax[1].set_xlabel("N_v + N_h"); ax[1].set_ylabel("relative sd per sweep (one chain)"); ax[1].grid(alpha=0.3, which="both")
    fig.suptitle("Per-sweep noise of the readings at the init", fontsize=10); fig.tight_layout(); fig.savefig(fd / "part1_noise.png", dpi=120); plt.close(fig)
    # figure 3: the comparator curve and the bank energy through training
    cc = jload(ROOT / "comparator_curve.json")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for variant, kinds, cs in (("bare", ("flip",), ("k",)), ("sr", ("flip", "hold"), ("tab:red", "tab:blue"))):
        rr = cc["variants"][variant]["rows"]; mags = sorted({r["dv_abs_V"] for r in rr})
        for kind, c in zip(kinds, cs):
            e = [np.mean([r["E_decision_J"] for r in rr if r["dv_abs_V"] == m and r["kind"] == kind]) * 1e15 for m in mags]
            ax[0].semilogx(np.array(mags) * 1e3, e, "o-", color=c, ms=3, label=f"{variant} {kind}" if variant == "sr" else "bare (Part O's circuit)")
    ax[0].set_xlabel("|input differential| (mV)"); ax[0].set_ylabel("energy per decision (fJ)"); ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3, which="both"); ax[0].set_title("StrongARM, PTM 65 nm, 1 V, 1 GHz", fontsize=9)
    for r in rows:
        S = r["_series"]
        if S.get("ebank"):
            y = np.array(S["ebank"]); ax[1].plot(S["w1"], y / y[0], lw=1, label=f"({r['n_v']}, {r['nh']})")
    ax[1].set_xlabel("w_eff along u1"); ax[1].set_ylabel("bank energy per sweep / init"); ax[1].legend(fontsize=7); ax[1].grid(alpha=0.3); ax[1].set_title("the comparator bank's supply energy through training (sr curve)", fontsize=9)
    fig.tight_layout(); fig.savefig(fd / "part2_comparator.png", dpi=120); plt.close(fig)
    # figure 4: Part 3, Q / Q_0 against w_eff per family and N with the full mean-field form; the dip depth against N
    fams = [f_ for f_ in ("r4_vlarge", "r4_hlarge", "diag") if f_ in an["part3_groups"]]
    if fams:
        fig, axes = plt.subplots(1, len(fams) + 1, figsize=(4.5 * (len(fams) + 1), 4), squeeze=False); axes = axes.ravel()
        cols = plt.cm.viridis(np.linspace(0, 0.9, 4))
        for ax, fam in zip(axes, fams):
            recs = [r for r in an["part3"].values() if (("diag" if r["diagonal"] else ("r4_vlarge" if r["n_v"] > r["n_h"] else "r4_hlarge")) == fam)]
            for r in sorted(recs, key=lambda r: (r["N"], r["seed"])):
                ci = [400, 800, 1600, 2000].index(round(r["N"])) if round(r["N"]) in (400, 800, 1600, 2000) else 0
                S = r["series"]; w = np.array(S["w"]); sel = w > 0.8
                if r["diagonal"]:
                    ax.plot(w[sel], np.array(S["phi_v"])[sel], "o-", color=cols[ci], ms=3, lw=1, label=f"N {round(r['N'])}" if r["seed"] == 0 else None)
                    ax.plot(w[sel], np.array(S["phi_v_mf"])[sel], "--", color=cols[ci], lw=0.8)
                    ax.set_ylabel("Phi_v / P_v (measured, mean field dashed)")
                else:
                    ax.plot(w[sel], np.array(S["Q_over_Q0"])[sel], "o-", color=cols[ci], ms=3, lw=1, label=f"N {round(r['N'])}" if r["seed"] == 0 else None)
                    ax.plot(w[sel], np.array(S["Q_mf_full"])[sel], "--", color=cols[ci], lw=0.8)
                    ax.set_ylabel("Q / Q_0 (measured, full mean field dashed)")
            ax.set_title(fam, fontsize=9); ax.set_xlabel("w_eff along u1"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
        ax = axes[-1]
        for fam, c in zip(fams, ("tab:red", "tab:blue", "k")):
            g = an["part3_groups"][fam]
            Ns = [r["N"] for r in g["rows"]]
            if fam != "diag":
                ax.loglog(Ns, [-r["dip_full"]["mean"] for r in g["rows"]], "o-", color=c, label=f"{fam}: dip of Q (full form)")
            ax.loglog(Ns, [r["layer_enh_v"]["mean"] for r in g["rows"]], "s--", color=c, ms=4, label=f"{fam}: layer enhancement v")
        ax.set_xlabel("N = sqrt(N_v N_h)"); ax.set_ylabel("dip of Q (of Q_0), layer enhancement (of P_L)"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=7); ax.set_title("the critical dip against N", fontsize=9)
        fig.tight_layout(); fig.savefig(fd / "part3_enhancement.png", dpi=120); plt.close(fig)
    print("figures in", fd)


# ---------------------------------------------------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------------------------------------------------
def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("declare"); s.add_argument("--spec", required=True); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", default=""); s.set_defaults(f=cmd_amend)
    s = sub.add_parser("bench"); s.add_argument("--N", nargs="*", type=int, default=[400, 2000]); s.add_argument("--shapes", nargs="*", default=["n200_b", "n400_r16b"]); s.add_argument("--sweeps", type=int, default=60); s.add_argument("--core", type=int, default=12); s.set_defaults(f=cmd_bench)
    s = sub.add_parser("comparator"); s.add_argument("--variants", nargs="*", default=["sr", "bare"]); s.add_argument("--mags", nargs="*", type=float, default=None); s.add_argument("--dv-prev", type=float, default=1e-2); s.add_argument("--core", type=int, default=12); s.set_defaults(f=cmd_comparator)
    s = sub.add_parser("verify"); s.set_defaults(f=cmd_verify)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True); s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int, default=None); s.add_argument("--tag", default=""); s.set_defaults(f=cmd_run)
    s = sub.add_parser("static"); s.add_argument("--shapes", nargs="+", required=True); s.add_argument("--seeds", nargs="*", type=int, default=[0, 1]); s.add_argument("--weff", nargs="*", type=float, default=None); s.add_argument("--chains", type=int, default=128); s.add_argument("--sweeps", type=int, default=300); s.add_argument("--burn", type=int, default=75); s.set_defaults(f=cmd_static)
    s = sub.add_parser("noise"); s.add_argument("--shapes", nargs="+", required=True); s.add_argument("--seeds", nargs="*", type=int, default=[0]); s.add_argument("--weff", nargs="*", type=float, default=None); s.add_argument("--chains", type=int, default=128); s.add_argument("--sweeps", type=int, default=300); s.add_argument("--burn", type=int, default=75); s.set_defaults(f=cmd_noise)
    s = sub.add_parser("queue"); s.set_defaults(f=cmd_queue)
    s = sub.add_parser("lane"); s.add_argument("--core", type=int, required=True); s.add_argument("--kinds", nargs="*", default=None); s.add_argument("--skip", nargs="*", default=None); s.set_defaults(f=cmd_lane)
    s = sub.add_parser("coord"); s.add_argument("--cores", type=int, default=3); s.add_argument("--note", default=""); s.set_defaults(f=cmd_coord)
    s = sub.add_parser("status"); s.set_defaults(f=cmd_status)
    for name in ("analyze", "figures", "tables"):
        s = sub.add_parser(name); s.set_defaults(f=lambda a, n=name: globals()[f"cmd_{n}"](a))
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
