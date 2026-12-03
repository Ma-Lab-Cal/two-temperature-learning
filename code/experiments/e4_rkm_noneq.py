"""Task clln-e4-rkm-noneq: the non-equilibrium character of the binarized Kirchhoff machine across its cascade (RESEARCH_PLAN.md effort 4 Q4 / E-F):
the entropy production rate, the stationary probability currents and the fluctuation-dissipation temperature per layer, as functions of the layer
ratio and of training, against the ordinary RBM and the temperature-matched (probit) RBM, with the two-temperature LOGISTIC RBM as the fourth
machine of the exact small instances. The estimators are clln_edges/rkm_noneq.py (module docstring: the chain, the periodic steady state, the
definitions); the training rows reuse the disorder scout's driver (experiments/e4_rkm_disorder.py: TwinRKM, ProbitRBM, BinaryRBM, the planted
generator, the 0.1x rates, the Bachtis first-transition estimator) with the chi chains replaced by the recording chain of rkm_noneq.

Parts (results under results/e4_rkm_noneq/):
  part0   the estimators on cases with a known answer (part0.json; also tests/test_e4_rkm_noneq.py)
  part1   the exact small instances (N_v + N_h = 20): a scan of the planted strength c per shape, the four machines on ONE coupling matrix
  run     one training row (shape, arm, seed): the Bachtis / disorder setting with sigma per sweep at every chi checkpoint and T_eff per layer at the FDR cadence
  analyze, figures, tables; bench, declare, amend, data, queue, coord, status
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

EXP = "e4_rkm_noneq"
ROOT = results_dir(EXP)
DISORDER_ROOT = results_dir("e4_rkm_disorder")
COORD = Path("coord/clln_edges_rkm_noneq_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

# the working sizes (the instruction of 2026-10-27, coordinator message 001): N 200 and N 500 for every quantity that is not a finite-size
# exponent, more realizations there; N 1000 for the scaling statements only
SHAPES = {"n200_a": ("planted100", 400), "n200_d": ("planted200", 200), "n200_b": ("planted400", 100),
          "n500_a": ("planted250", 1000), "n500_d": ("planted500", 500), "n500_b": ("planted1000", 250),
          "n1000_a": ("planted500", 2000), "n1000_d": ("planted1000", 1000), "n1000_b": ("planted2000", 500)}
NEW_DATASETS = {f"planted{n}": dict(kind="planted", n_v=n, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0) for n in (100, 200, 250, 400)}
SIZES = {}
for _k, (_ds, _nh) in SHAPES.items():
    SIZES.setdefault(_ds, []).append(_nh)
ARMS = ("paper", "rbm_pcd", "rbm_t")
SEEDS = {"n200": [0, 1, 2, 3, 4], "n500": [0, 1, 2], "n1000": [0, 1, 2]}
# the budget and the chi cadence per size family: the first transition's step scales as N^-1/2 at the fixed rate (1600 at N 500, 740 at N 2000,
# the disorder scout's rbm_t peaks), the second (covariance mode 1) departs at about 1.5x the mean's
SCHEDULE = {"n200": dict(steps=6000, chi_schedule=[(6000, 20)], fdr_every=100),
            "n500": dict(steps=4000, chi_schedule=[(4000, 20)], fdr_every=200),
            "n1000": dict(steps=3000, chi_schedule=[(3000, 20)], fdr_every=200)}
EPS0 = 0.02                       # the dimensionless FDR field: eps = EPS0 / beta_lin(layer) on the pre-gain field
PART1_SHAPES = [(4, 16), (8, 12), (10, 10), (12, 8), (16, 4)]
PART1_WEFF = [0.8, 1.0, 1.2, 1.5]                      # the declared points (the frozen-normalization machines' w_eff along u1)
PART1_SCAN = [0.0, 0.3, 0.5, 0.65, 0.8, 0.9, 1.0, 1.1, 1.2, 1.35, 1.5, 1.8, 2.2]   # the cheap quantities' scan (0.0 = the random init, c = 0)
PART1_SEEDS = [0, 1]

_ORIG = {}


def family_of(shape):
    return shape.split("_")[0]


def install():
    """Install the disorder driver's machinery (and the scouts' under it), then move the roots and the coordination file to this task's and add the
    small planted sets (never at import)."""
    if _ORIG:
        return
    Dz.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, DATASETS=dict(C.DATASETS))
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT
    C.DATASETS.update(NEW_DATASETS)


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()
    Dz.restore()


def shape_of(name):
    return SHAPES[name]


Q_ARMS = ("paper_q0p1", "paper_q1")      # amendment 2 (d): the circuit with quenched comparator offsets (the disorder scout's arms, installed by Dz.install)


def get_rates():
    """The disorder scout's rates (0.1 x the collapse scout's sized rates: the circuit's on paper, rbm_t and the offset arms, the RBM's on rbm_pcd), the same on every set."""
    r = {}
    for name in C.DATASETS:
        r[name] = {}
        for arm in ARMS + Q_ARMS:
            r[name][arm] = B.RATE_FACTOR * C.SCOUT_RATES["rbm_pcd" if arm == "rbm_pcd" else "paper"]
    return r


def run_setting(dataset, nh, shape):
    S = dict(B.SETTING); S["sizes"] = SIZES
    sch = SCHEDULE[family_of(shape)]
    S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]; S["steps"] = S["steps_mnist"] = int(sch["steps"]); S["chi_every"] = 10 ** 9
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, nh, dataset, S)
    S["fdr_every"] = int(sch["fdr_every"]); S["eps0"] = EPS0
    return S


# ---------------------------------------------------------------------------------------------------------------------
# the run: the disorder row with the recording chain
# ---------------------------------------------------------------------------------------------------------------------
class Run(Dz.Run):
    """The disorder scout's row (arms paper, rbm_pcd, rbm_t) whose chi chains are rkm_noneq.run_chain: the same block-Gibbs law (tested), the same
    128 persistent chains and 300 sweeps, with the per-sweep entropy production recorded, and at the FDR cadence the per-layer T_eff along u1 / v1."""

    def chain(self):
        return Q.chain_of(self.model)

    def fdr_due(self, step):
        return step % self.setting["fdr_every"] == 0

    def chi_and_tau(self, U, k, V=None):
        m = self.model; S = self.setting; Bn = S["chi_chains"]; n = S["chi_sweeps"]
        ch = self.chain()
        seed = 777 + self.seed
        gen = torch.Generator().manual_seed(seed)
        idx = self.rng.choice(self.X.shape[0], Bn, replace=True)
        v0 = (self.X[idx].double() / self.half)
        Uk = torch.tensor(U[:, :k], dtype=torch.float64); Vk = torch.tensor(V[:, :k], dtype=torch.float64)
        rec = Q.run_chain(ch, v0, n, gen, dirs_v=Uk, dirs_h=Vk)
        burn = n // 4
        out = self._moments(rec.mv / self.n_v, burn, k, self.n_v)
        out["hidden"] = self._moments(rec.mh / self.nh, burn, k, self.nh)
        out["cross"] = self._cross(rec.mv / self.n_v, rec.mh / self.nh, burn, k, self.n_v, self.nh)      # task clln-e4-rkm-closure
        ent = Q.entropy_summary(rec, burn, self.n_v + self.nh)
        extra = {f"sig_{kk}": vv for kk, vv in ent.items()}
        gh = ch.gain_h(); gv = ch.gain_v()
        extra.update(gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()), gain_h_cv=float(gh.std() / gh.mean()) if gh.numel() > 1 else 0.0,
                     gain_v_cv=float(gv.std() / gv.mean()) if gv.numel() > 1 else 0.0,
                     beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()))
        if isinstance(ch, Q.CircuitChain):
            extra.update(M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        self._fdr_count = getattr(self, "_fdr_count", 0)
        if self._fdr_pending:
            self._fdr_pending = False
            t0 = time.time()
            for layer, d, bl in (("v", Uk[:, 0], extra["beta_lin_v"]), ("h", Vk[:, 0], extra["beta_lin_h"])):
                eps = S["eps0"] / bl
                M0 = (rec.mv if layer == "v" else rec.mh)[burn:, :, 0]
                mult = (1.0, 2.0) if self._fdr_count % 2 == 0 else (1.0,)
                f = Q.fdr_layer(ch, layer, d, eps, v0, n, seed, burn, multipliers=mult, M0=M0)
                if len(mult) == 1:
                    f.update(R_x2=float("nan"), R_x2_se=float("nan"), linearity=float("nan"))
                for kk in ("chi", "chi_within", "R", "R_se", "R_x2", "R_x2_se", "T_eff", "T_eff_se", "T_eff_within", "T_eff_within_se", "linearity", "eps", "shift", "mabs"):
                    extra[f"fdr_{layer}_{kk}"] = f[kk]
                extra[f"fdr_{layer}_T_eff_beta_lin"] = f["T_eff"] * bl; extra[f"fdr_{layer}_T_eff_within_beta_lin"] = f["T_eff_within"] * bl
            extra["t_fdr"] = time.time() - t0; self._fdr_count += 1
        self._extra = extra
        return out

    def checkpoint(self, step):
        self._extra = {}; self._fdr_pending = self.chi_due(step) and self.fdr_due(step)
        row = super().checkpoint(step)
        row.update(self._extra)
        return row

    def train(self):
        self._fdr_pending = False
        super().train()


def make_run(shape, arm, seed, steps=None, tag="", setting=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, shape)
    return Run(ds, arm, nh, seed, "cpu", S, get_rates(), steps=steps, tag=tag, every=25)


# ---------------------------------------------------------------------------------------------------------------------
# data, bench
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    rep = {}
    for name in sorted({v[0] for v in SHAPES.values()}):
        D = C.get_data(name); S = D["spins"]; ce = D["cov_eig"]
        rep[name] = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), cov_eig_top4=ce[:4].tolist(), cov_eig_median=float(np.median(ce)))
        other = DISORDER_ROOT / "data" / f"{name}.npz"
        if other.exists():
            rep[name]["equals_disorder_file"] = bool(np.array_equal(np.load(other)["spins"], S))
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
            r._fdr_pending = False; t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
            r._fdr_pending = True; t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi_fdr = time.time() - t
            t = time.time(); r.operating_points(); t_ops = time.time() - t
            t = time.time(); rkm.svd_np(W); t_svd = time.time() - t
            sch = SCHEDULE[family_of(shape)]
            n_chi = sum(((u - (sch["chi_schedule"][i - 1][0] if i else 0)) // e) for i, (u, e) in enumerate(sch["chi_schedule"]))
            n_fdr = sch["steps"] // sch["fdr_every"]
            n_sv = sch["steps"] // 25
            est = (sch["steps"] * t_upd + n_chi * (t_chi + t_ops + t_svd) + n_fdr * (t_chi_fdr - t_chi) + n_sv * t_svd) / 3600
            row = dict(n_v=r.n_v, nh=nh, N=r.N, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_chi_s=t_chi, t_chi_with_fdr_s=t_chi_fdr, t_ops_s=t_ops,
                       n_chi=n_chi, n_fdr=n_fdr, est_row_h=est, load_at_bench=float(open("/proc/loadavg").read().split()[0]))
            out[f"{shape}_{arm}"] = row
            print(shape, arm, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            jdump(out, ROOT / "bench.json")
    tot = {}
    for fam, seeds in SEEDS.items():
        h = sum(out[f"{s}_{arm}"]["est_row_h"] for s in SHAPES if family_of(s) == fam for arm in ARMS if f"{s}_{arm}" in out) * len(seeds)
        tot[fam] = h
    out["_plan_lane_hours"] = dict(tot, total=sum(tot.values()))
    jdump(out, ROOT / "bench.json"); print("plan lane-hours", json.dumps(out["_plan_lane_hours"]))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-noneq",
        base="the disorder scout's declaration results/e4_rkm_disorder/declared.json (branch clln-e4-rkm-disorder, fe058ce2) and under it the off-diagonal and Bachtis scouts', for every clause not restated here: the machines (paper = the binarized circuit, rbm_pcd = the +-1 RBM at the Bachtis init, rbm_t = the matched probit RBM), the 0.1x sized rates, PCD-1 with minibatch 64, the planted generator (c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0), the chi chains (128 persistent chains, 300 sweeps, burn 75), the first-transition estimator (first_window / peak_first)",
        question="what kind of phase transitions the two-temperature learning machine has and how they differ from the equilibrium RBM's: the entropy production rate, the stationary probability currents and the fluctuation-dissipation relation per layer as functions of the layer ratio and of training (2026-10-27)",
        definitions="clln_edges/rkm_noneq.py module docstring: the alternating block-Gibbs chain and its two phases pi_A (after the hidden half step) and pi_B (after the visible one); the entropy production per sweep sigma = <ln P_h(h'|v) - ln P_h(h|v)> + <ln P_v(v'|h') - ln P_v(v|h')> under the time-reversed protocol, equal to the Jeffreys divergence KL(pi_A||pi_B) + KL(pi_B||pi_A) in the exact stationary state; its linearized part (the link ln-odds replaced by its slope at zero: exact for the logistic, the two-temperature part of a probit machine) and the remainder (the comparator nonlinearity's); the half-step net currents J(x->x') = pi(x) P(x->x') - pi(x') P(x'->x) and their total magnitude; the Boltzmann fit (W, a, b by maximum likelihood on pi_B, KL(pi_B || p*) and its ratio to H(pi_B)); the FDR field eps d on one layer's pre-gain field in W units (the circuit's M unchanged), T_eff = var(d.s) / (d<d.s>/d eps) with the full and the within-chain fluctuation (the within-chain reading is the declared one once a state is ordered: the chains do not switch modes on 300 sweeps), the dimensionless reading T_eff x beta_lin(layer) with beta_lin = beta (logistic), sqrt(2/pi) g (probit), sqrt(2/pi) sqrt(beta N_other) <1/M> (circuit)",
        part0=dict(
            cases=["the conditionals of CircuitChain, ProbitChain and LogisticChain equal TwinRKM.relax/binarize, ProbitRBM.field and BinaryRBM's sigmoid(2h) in law (max difference under 1e-12)",
                   "the ordinary RBM at (5, 6): exact sigma, total variation |pi_A - pi_B|, total current and KL to the Boltzmann fit all under 1e-9; the sampled sigma zero within 2 standard errors",
                   "the two-temperature logistic chain of two spins (N_v = N_h = 1, w 0.7, beta_h 1.5, beta_v 0.5): the exact code equals the hand-computed value 0.311802 nats per sweep; the identity sigma = (beta_v - beta_h) <Delta E_h> on a (4, 6) two-temperature instance",
                   "the probit chain at (1, 1) with symmetric gains: sigma 0 exactly (the two conditionals are compatible); at (2, 1) and (1, 2) sigma > 0 (the brief's 'zero at N_v = N_h with symmetric normalization' holds for the logistic link and for one node per layer only: the probit's ln-odds is not linear in the field, 2 L(a) != L(2a), so two probit conditionals on a shared linear field are the conditionals of no joint distribution; the circuit at N_v = N_h is therefore predicted NON-zero, small at the init and growing with the ordering)",
                   "the sampled sigma against the exact one on a (5, 6) circuit and two-temperature instance within 2 standard errors (the control-variate estimator, the total energy change per sweep as the zero-mean covariate)",
                   "the exact FDR on the equilibrium RBM: T_eff 1.000 on both layers in a paramagnetic and in an ordered instance (linearity 1.000 at 2 eps); the sampled FDR 1.00 within 2 standard errors in the paramagnetic instance"],
            file="part0.json and tests/test_e4_rkm_noneq.py"),
        part1=dict(
            shapes=PART1_SHAPES, seeds=PART1_SEEDS,
            couplings="W = sigma0 (Z + c u0 v0^T), Z i.i.d. N(0, 1), u0 and v0 unit vectors of +-1/sqrt(N) entries, sigma0 1e-3 S; c = 0 is the random init; the four machines on ONE W: the circuit (beta 0.1, leak 1e-4 S), the matched probit RBM (frozen c_h, c_v), the two-temperature logistic RBM on W_rbm = sqrt(beta) W / (sigma0 (N_v N_h)^(1/4)) at (beta_h, beta_v) = ((N_h/N_v)^(1/4), (N_v/N_h)^(1/4)) (the matched RBM's conditionals to first order in the field) and the ordinary RBM on W_rbm at (1, 1)",
            w_eff="the three frozen-normalization machines share one w_eff along u1 (the top left singular vector of W) by construction; c is set by bisection so that it equals the declared point; the circuit's own w_eff (the collapse scout's formula with the per-node M) is reported beside it and is LOWER at these sizes: along a pure planted mode the circuit's gain saturates at sqrt(2 beta / pi) = 0.25 because M_j grows with the planted part (found while building the estimators, 2026-10-27, before any Part 1 row), so the circuit's small-N transition is read from its own chi peak over the c scan, not from the shared w_eff",
            points=dict(declared=PART1_WEFF, scan=PART1_SCAN, currents="the total current on the declared points and the random init at seed 0 (the 2^16 x 2^16 pair sums cost minutes per instance); sigma, |pi_A - pi_B|, KL to the Boltzmann fit, chi per layer and the exact T_eff per layer on every scan point and seed"),
            predictions=dict(
                rbm="sigma, current, |pi_A - pi_B| and KL all zero (under 1e-9) at every shape and w_eff; T_eff 1.000 on both layers",
                rbm_2t="zero at N_v = N_h (equal betas); off the diagonal sigma = (beta_v - beta_h) <Delta E_h> > 0 growing with |ln(N_v/N_h)| at fixed w_eff and with w_eff; T_eff(h) x beta_h and T_eff(v) x beta_v near 1 in the paramagnetic regime (each layer at its own temperature), departing near and above the transition",
                rbm_t="the two-temperature values plus the probit's nonlinearity: non-zero on the diagonal, of order 1e-3 of the off-diagonal value at the init (the ln-odds' cubic term 0.073 a^3 against 1.596 a at a 0.4) and growing with w_eff",
                circuit="non-zero at every shape including the diagonal (the per-node normalization adds a third source: the two half steps read W through different per-node gains, M_j against M_i), growing with |ln(N_v/N_h)|; the brief's prediction (zero on the diagonal) is the logistic chain's and is expected to FAIL for the circuit; the distance to the Boltzmann family at most a few percent of H(pi) at ratio 4 (the brief) and under 1 percent on the diagonal",
                transition="sigma per spin against w_eff rises through the first transition with a maximum or a kink within the chi peak's width; on the exact instances the slope of sigma against c changes sign or magnitude at the c of the chi peak of the same machine",
                numbers=dict(rbm_2t_sigma_per_spin_ratio4_weff1="0.01 to 0.1 nats per sweep per spin (the two-spin exact value 0.31 at beta ratio 3 and w 0.7 scaled by the smaller per-spin fields)", kl_over_H_ratio4="under 0.05", kl_over_H_diag_circuit="under 0.01"))),
        part2=dict(
            shapes={k: dict(dataset=v[0], n_v=C.DATASETS[v[0]]["n_v"], nh=v[1], N=math.sqrt(C.DATASETS[v[0]]["n_v"] * v[1])) for k, v in SHAPES.items()},
            sizes="the instruction (coordinator message 001, 2026-10-27T05:42Z): N 200 and N 500 are the working sizes for every quantity that is not a finite-size exponent (sigma, its peak, the per-layer T_eff, the onset against the product of the betas), with 5 realizations at N 200 and 3 at N 500; N 1000 (the brief's shapes (500, 2000), (1000, 1000), (2000, 500)) with 3 realizations for the scaling statements only; recorded here before any row ran",
            seeds=SEEDS, schedule=SCHEDULE, arms=list(ARMS), eps0=EPS0,
            observables=["at every chi checkpoint: the usual chi, chih, tau, mabs, binder, chiabs along u1..u6 and v1..v6 (the Bachtis columns), w_eff per direction; sigma per sweep and per spin (raw and control-variate, with standard errors over the 128 chains), its two halves, its linearized part and the remainder, <Delta E_h>, the mean gains and their spread per layer",
                         "at every fdr_every updates: T_eff per layer along u1 (visible) and v1 (hidden) from +-eps and +-2 eps on common random numbers, the full and within-chain fluctuation, the linearity ratio R(2 eps)/R(eps), T_eff x beta_lin per layer and the ratio T_eff(h)/T_eff(v)",
                         "per row: the first-transition window and peak (the Bachtis estimator on chi along u1), the step and w_eff of sigma's maximum and of its slope change (two-segment fit against w_eff inside and around the window), sigma at the init, at the chi peak and at the end; the departures of the data modes"],
            predictions=dict(
                circuit="sigma per spin > 0 at every shape, larger off the diagonal by a factor growing with |ln(N_v/N_h)| (at ratio 4 at least 3x the diagonal value at the init); through the first transition sigma rises and shows a maximum or a kink within the chi peak's width (a non-equilibrium transition carries a singular derivative of the entropy production at the critical point); on the diagonal the nonlinear and normalization parts carry the whole value (the linearized two-temperature part near zero at the init)",
                rbm_t="the circuit's off-diagonal sigma within a factor 2 (the two-temperature part equal, the normalization part absent), the diagonal value smaller than the circuit's (the probit nonlinearity only)",
                rbm="sigma zero within 2 standard errors at every checkpoint and shape (the control-variate estimator)",
                teff=dict(rbm="T_eff 1.00 +- 0.05 on both layers at every checkpoint in the paramagnetic regime; the within-chain reading 1.00 in the ordered regime",
                          two_temperature="T_eff(h) x beta_lin(h) and T_eff(v) x beta_lin(v) near 1 in the paramagnetic regime on the circuit and rbm_t, so the ratio T_eff(h)/T_eff(v) in the shared energy units (siemens) is beta_lin(v)/beta_lin(h) = sqrt(N_v/N_h): 0.5 at (N_v, N_h) ratio 1:4, 2 at 4:1, 1 on the diagonal (the brief's 'ratio of the two sigma_t' in its own units; the colder layer is the one whose comparator reads the LARGER other layer); the ratio departs from this value near and above the transition where the layers' fluctuations couple",
                          numbers=dict(ratio_1_to_4=0.5, ratio_4_to_1=2.0, diag=1.0, band=0.15)),
                scaling="sigma per spin at the init is size-independent at a fixed layer ratio (the per-spin fields are size-free by the noise rule) and the peak value grows with N at most logarithmically; T_eff ratios size-independent"),
            decision="the circuit is 'a two-temperature non-equilibrium steady state with a transition' if (a) sigma is non-zero off the diagonal beyond 5 standard errors at every size with the ratio dependence above, (b) sigma against w_eff has a maximum or a slope change at the first transition (inside the window, on at least 2 of 3 realizations at N 500 and 4 of 5 at N 200 per off-diagonal shape), (c) the per-layer T_eff ratio is within the band in the paramagnetic regime; if (b) fails the transition is 'mean-field in the order parameter with a featureless dissipation'; a non-zero diagonal sigma is 'the comparator's own irreversibility' and is quantified against the off-diagonal value"),
        compute=dict(lanes="CPU only, single-thread torch (OMP and torch threads 1) on logical cores 12, 13 and 14, no GPU process; no pace rule (the priority), the replica's pace logged every 30 min read-only into pace_log.txt",
                     budget="about one day; costs per row in bench.json, lane-hours in bench.json _plan_lane_hours",
                     order=["Part 0 (minutes)", "bench", "Part 2 N 200 (all seeds) and N 500 seeds 0, 1 on lanes 1 and 2; Part 1 on lane 3", "Part 2 N 1000 seeds 0, 1; N 500 seed 2", "Part 2 N 1000 seed 2 and N 200 seeds 3, 4 (the extra realizations)", "Part 1 planted w_eff 1.5 and the scan's upper points"],
                     cut_order=["Part 2's third realizations at N 1000 (and the fourth and fifth at N 200)", "Part 1's planted w_eff 1.5 rows and the scan points above 1.5"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# Part 0: the known answers
# ---------------------------------------------------------------------------------------------------------------------
def part0_cases():
    out = {}
    # conditionals against the stock models
    n_v, n_h = 12, 9
    S = dict(C.SETTING); m = C.make_rkm(n_v, n_h, 3, "cpu", S)
    g = torch.Generator().manual_seed(11); m.b = torch.randn(n_h, generator=g, dtype=torch.float64) * 3e-4; m.a = torch.randn(n_v, generator=g, dtype=torch.float64) * 3e-4
    x = torch.where(torch.rand(5, n_v, generator=g) < 0.5, 1.0, -1.0).double(); y = torch.where(torch.rand(5, n_h, generator=g) < 0.5, 1.0, -1.0).double()
    ch = Q.chain_of(m)
    pr = rkm.ProbitRBM(n_v, n_h, 1e-3, 3, 0.1, dtype=torch.float64); pr.b = m.b.clone(); cp = Q.chain_of(pr)
    rb = rkm.BinaryRBM(n_v, n_h, 0.3, 3, dtype=torch.float64); cr = Q.chain_of(rb)
    out["conditionals"] = dict(circuit_arg_h_vs_relax=float((ch.arg_h(x) - m.relax_y(x * m.half) / m.sigma_t(n_v)).abs().max()),
                               circuit_arg_v_vs_relax=float((ch.arg_v(y) - m.relax_x(y * m.half) / m.sigma_t(n_h)).abs().max()),
                               probit_arg_h_vs_probitrbm=float((cp.arg_h(x) - pr.field_h(x)).abs().max()),
                               rbm_p_plus_vs_sigmoid=float((cr.p_plus(cr.arg_h(x)) - torch.sigmoid(2 * (x @ rb.W + rb.b[None]))).abs().max()))
    # the equilibrium RBM at (5, 6) and the two-temperature identity at (4, 6)
    W, _, _ = Q.planted_W(5, 6, 4.0, 2); fam = Q.machine_family(W, 5, 6)
    ex = Q.exact_stationary(fam["rbm"])
    out["rbm_5x6"] = dict(sigma=ex["sigma"], tv_AB=ex["tv_AB"], current=ex["current"], kl_B=ex["fit_B"]["kl"], kl_A=ex["fit_A"]["kl"])
    gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(256, 5, generator=gen) < 0.5, 1.0, -1.0).double()
    rec = Q.run_chain(fam["rbm"], v0, 2000, gen); s = Q.entropy_summary(rec, 500, 11)
    out["rbm_5x6"].update(sampled_sigma_cv=s["sigma_cv"], sampled_sigma_cv_se=s["sigma_cv_se"], sampled_sigma_raw=s["sigma"], sampled_sigma_raw_se=s["sigma_se"])
    W46, _, _ = Q.planted_W(4, 6, 30.0, 0); f46 = Q.machine_family(W46, 4, 6); c2 = f46["rbm_2t"]; ex2 = Q.exact_stationary(c2, currents=False, fit=False)
    out["rbm_2t_4x6_identity"] = dict(sigma=ex2["sigma"], two_temperature_form=(c2.beta_v - c2.beta_h) * ex2["dE_h"], beta_h=c2.beta_h, beta_v=c2.beta_v)
    # two spins
    w = 0.7; bh, bv = 1.5, 0.5
    c = Q.LogisticChain(torch.tensor([[w]], dtype=torch.float64), beta_h=bh, beta_v=bv); ex = Q.exact_stationary(c, fit=False)
    ph = 1 / (1 + math.exp(-2 * bh * w)); pv = 1 / (1 + math.exp(-2 * bv * w))
    lsig = lambda z: -math.log1p(math.exp(-z))
    sh = sum((pv if vh == 1 else 1 - pv) * (ph if vhp == 1 else 1 - ph) * (lsig(2 * bh * w * vhp) - lsig(2 * bh * w * vh)) for vh in (1, -1) for vhp in (1, -1))
    sv = sum((ph if vh == 1 else 1 - ph) * (pv if vph == 1 else 1 - pv) * (lsig(2 * bv * w * vph) - lsig(2 * bv * w * vh)) for vh in (1, -1) for vph in (1, -1))
    out["two_spins"] = dict(sigma_code=ex["sigma"], sigma_hand=sh + sv, sigma_h_code=ex["sigma_h"], sigma_h_hand=sh, sigma_v_code=ex["sigma_v"], sigma_v_hand=sv, w=w, beta_h=bh, beta_v=bv)
    # probit compatibility
    pc = {}
    for (nv_, nh_) in ((1, 1), (2, 1), (1, 2), (3, 3), (2, 2)):
        Wp = torch.full((nv_, nh_), 3e-3, dtype=torch.float64); cc = Q.ProbitChain(Wp, g_h=400.0, g_v=400.0)
        e = Q.exact_stationary(cc, fit=False); pc[f"{nv_}x{nh_}"] = dict(sigma=e["sigma"], tv_AB=e["tv_AB"], current=e["current"])
    out["probit_symmetric"] = pc
    # sampled against exact on (5, 6)
    W, _, _ = Q.planted_W(5, 6, 20.0, 1); fam = Q.machine_family(W, 5, 6); se = {}
    for name in ("circuit", "rbm_2t", "rbm_t"):
        e = Q.exact_stationary(fam[name], currents=False, fit=False)
        gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(256, 5, generator=gen) < 0.5, 1.0, -1.0).double()
        rec = Q.run_chain(fam[name], v0, 2000, gen); s = Q.entropy_summary(rec, 500, 11)
        se[name] = dict(exact=e["sigma"], exact_lin=e["sigma_lin"], sampled_cv=s["sigma_cv"], sampled_cv_se=s["sigma_cv_se"], sampled_lin_cv=s["sigma_lin_cv"],
                        z=(s["sigma_cv"] - e["sigma"]) / s["sigma_cv_se"] if s["sigma_cv_se"] > 0 else None, dE_h_exact=e["dE_h"], dE_h_sampled=s["dE_h"])
    out["sampled_vs_exact_5x6"] = se
    # the FDR on the RBM
    fd = {}
    for label, cc in (("paramagnetic", 4.0), ("ordered", 25.0)):
        W, _, _ = Q.planted_W(5, 6, cc, 2); fam = Q.machine_family(W, 5, 6); u1, v1 = Q.top_direction(fam["rbm"].W)
        row = dict(weff_rbm=Q.effective_coupling_rbm(fam["rbm"].W.numpy(), u1), weff_circuit=Q.effective_coupling_circuit(fam["circuit"], u1))
        for layer, d in (("v", u1), ("h", v1)):
            exf = Q.exact_layer_response(fam["rbm"], layer, torch.tensor(d), 0.02)
            row[f"exact_{layer}"] = dict(T_eff=exf["T_eff"], linearity=exf["linearity"], chi=exf["chi"])
            if label == "paramagnetic":
                gen = torch.Generator().manual_seed(0); v0 = torch.where(torch.rand(128, 5, generator=gen) < 0.5, 1.0, -1.0).double()
                sf = Q.fdr_layer(fam["rbm"], layer, torch.tensor(d), 0.02, v0, 1200, 5, 300)
                row[f"sampled_{layer}"] = dict(T_eff=sf["T_eff"], T_eff_se=sf["T_eff_se"], T_eff_within=sf["T_eff_within"], linearity=sf["linearity"], chi=sf["chi"])
            for name in ("rbm_2t", "rbm_t", "circuit"):
                bl = float(fam[name].beta_lin_h().mean() if layer == "h" else fam[name].beta_lin_v().mean())
                exf = Q.exact_layer_response(fam[name], layer, torch.tensor(d), 0.02 / bl)
                row[f"exact_{name}_{layer}"] = dict(T_eff_beta_lin=exf["T_eff"] * bl, linearity=exf["linearity"], chi=exf["chi"])
        fd[label] = row
    out["fdr_rbm"] = fd
    return out


def cmd_part0(a):
    t = time.time(); out = part0_cases(); out["_seconds"] = time.time() - t
    jdump(out, ROOT / "part0.json"); print(json.dumps(out, indent=1, default=str)[:6000])


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the exact small instances
# ---------------------------------------------------------------------------------------------------------------------
def set_shared_weff(n_v, n_h, w_target, seed, c_max=400.0):
    """c by bisection so that the frozen-normalization machines' w_eff along u1 equals w_target (w_target 0.0 = the random init, c = 0)."""
    def weff_of(c):
        W, _, _ = Q.planted_W(n_v, n_h, c, seed)
        u1, _ = Q.top_direction(W)
        fam = Q.machine_family(W, n_v, n_h)
        return Q.effective_coupling_rbm(fam["rbm"].W.numpy(), u1), W
    if w_target <= 0:
        w, W = weff_of(0.0); return 0.0, W, w
    lo, hi = 0.0, c_max; w_lo, _ = weff_of(lo)
    if w_target <= w_lo:
        raise ValueError(f"set_shared_weff: the target shared w_eff {w_target:.4f} is at or below the bulk edge {w_lo:.4f} of the realization (N_v {n_v}, N_h {n_h}, seed {seed}): "
                         f"a target there is a bulk direction, not a planted mode (w_target 0 is the random init); task clln-e4-rkm-selfconsistent Part 3")
    for _ in range(60):
        c = 0.5 * (lo + hi); w, W = weff_of(c)
        if w < w_target:
            lo = c
        else:
            hi = c
    c = 0.5 * (lo + hi); w, W = weff_of(c)
    return c, W, w


def part1_point(n_v, n_h, w_target, seed, with_currents):
    c, W, w_shared = set_shared_weff(n_v, n_h, w_target, seed)
    u1, v1 = Q.top_direction(W); fam = Q.machine_family(W, n_v, n_h)
    rec = dict(n_v=n_v, n_h=n_h, seed=seed, w_target=w_target, c=c, weff_shared=w_shared, weff_circuit=Q.effective_coupling_circuit(fam["circuit"], u1),
               weff_rbm_t=Q.effective_coupling_probit(fam["rbm_t"], u1), sv_top3=np.linalg.svd(W.numpy(), compute_uv=False)[:3].tolist(), machines={})
    for name, ch in fam.items():
        t = time.time()
        ex = Q.exact_stationary(ch, currents=with_currents, fit=True)
        row = {k: ex[k] for k in ("tv_AB", "H_A", "H_B", "kl_AB", "kl_BA", "sigma_jeffreys", "sigma_h", "sigma_v", "sigma", "sigma_lin", "sigma_nl", "sigma_per_spin", "dE_h")}
        if with_currents:
            row.update(current_h=ex["current_h"], current_v=ex["current_v"], current=ex["current"])
        row.update(fit_B=ex["fit_B"], fit_A=ex["fit_A"])
        for layer, d in (("v", u1), ("h", v1)):
            bl = float(ch.beta_lin_h().mean() if layer == "h" else ch.beta_lin_v().mean())
            f = Q.exact_layer_response(ch, layer, torch.tensor(d), EPS0 / bl)
            row[f"fdr_{layer}"] = dict(T_eff=f["T_eff"], T_eff_beta_lin=f["T_eff"] * bl, chi=f["chi"], linearity=f["linearity"], beta_lin=bl, mean=f["mean"])
        row["T_ratio_h_over_v"] = row["fdr_h"]["T_eff"] / row["fdr_v"]["T_eff"] if row["fdr_v"]["T_eff"] else None
        if name == "rbm_2t":
            row["two_temperature_form"] = (ch.beta_v - ch.beta_h) * ex["dE_h"]
        if name == "circuit":
            row.update(M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()), gain_h_cv=float(ch.gain_h().std() / ch.gain_h().mean()), gain_v_cv=float(ch.gain_v().std() / ch.gain_v().mean()))
        row["seconds"] = time.time() - t
        rec["machines"][name] = row
    return rec


def cmd_part1(a):
    (ROOT / "part1").mkdir(parents=True, exist_ok=True)
    shapes = [tuple(int(x) for x in s.split("x")) for s in a.shapes] if a.shapes else PART1_SHAPES
    for (n_v, n_h) in shapes:
        for seed in (a.seeds or PART1_SEEDS):
            p = ROOT / "part1" / f"{n_v}x{n_h}_s{seed}.json"
            rec = jload(p) if p.exists() else dict(n_v=n_v, n_h=n_h, seed=seed, points={})
            pts = a.points or PART1_SCAN
            for w in pts:
                key = f"{w:g}"
                cur = bool(a.currents)
                if key in rec["points"] and (not cur or "current" in rec["points"][key]["machines"]["rbm"]):
                    continue
                t = time.time(); rec["points"][key] = part1_point(n_v, n_h, w, seed, cur)
                jdump(rec, p)
                mc = rec["points"][key]["machines"]
                print(f"{n_v}x{n_h} s{seed} w {w:g} c {rec['points'][key]['c']:.2f} wcirc {rec['points'][key]['weff_circuit']:.3f} | sigma/spin " +
                      " ".join(f"{n} {mc[n]['sigma_per_spin']:.3e}" for n in mc) + f" | kl/H circ {mc['circuit']['fit_B']['kl_over_H']:.2e} | T_h/T_v circ {mc['circuit']['T_ratio_h_over_v']:.3f} rbm_2t {mc['rbm_2t']['T_ratio_h_over_v']:.3f} | {time.time() - t:.0f}s", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# amendment 2: static evaluations (sigma at the init against the temperature ratio, the diagonal residual against N, the end states)
# ---------------------------------------------------------------------------------------------------------------------
RHO_SHAPES = [(400, 400), (283, 566), (200, 800), (100, 1600), (50, 3200), (25, 6400), (800, 200), (1600, 100)]     # N 400 at rho 1, sqrt2, 2, 4, 8, 16 and the mirrors of 2 and 4
DIAG_SIZES = [200, 500, 1000, 2000, 4000]


def static_eval(model, n_v, n_h, seed, u=None, v=None, chains=128, sweeps=300):
    """The recording chain on a model as it stands, from random +-1 visible rows: sigma per spin and its parts, the flips per half step, the
    magnetization along the top singular pair (|m| and chi per layer)."""
    ch = Q.chain_of(model)
    W = ch.W.numpy(); U, S, Vt = np.linalg.svd(W, full_matrices=False)
    u = U[:, 0] if u is None else u; v = Vt[0] if v is None else v
    gen = torch.Generator().manual_seed(777 + seed)
    v0 = torch.where(torch.rand(chains, n_v, generator=gen) < 0.5, 1.0, -1.0).double()
    rec = Q.run_chain(ch, v0, sweeps, gen, dirs_v=torch.tensor(u[:, None]), dirs_h=torch.tensor(v[:, None]))
    burn = sweeps // 4
    ent = Q.entropy_summary(rec, burn, n_v + n_h)
    mv = rec.mv[burn:, :, 0]; mh = rec.mh[burn:, :, 0]
    out = dict(n_v=n_v, n_h=n_h, seed=seed, sigma_per_spin=ent["sigma_per_spin"], sigma_per_spin_se=ent["sigma_per_spin_se"], sigma_lin_per_spin=ent["sigma_lin_cv"] / (n_v + n_h),
               sigma_nl_per_spin=ent["sigma_nl_cv"] / (n_v + n_h), sigma_h=ent["sigma_h"], sigma_v=ent["sigma_v"], dE_h=ent["dE_h"], flip_h=ent["flip_h"], flip_v=ent["flip_v"],
               flips_per_sweep=Q.flips_per_sweep(ent, n_v, n_h), chi_v=float(mv.var()), chi_h=float(mh.var()), mabs_v=float(np.abs(mv.mean(0)).mean() / math.sqrt(n_v)),
               mabs_h=float(np.abs(mh.mean(0)).mean() / math.sqrt(n_h)), m_rms_v=float(np.sqrt((mv ** 2).mean()) / math.sqrt(n_v)), m_rms_h=float(np.sqrt((mh ** 2).mean()) / math.sqrt(n_h)),
               weff_u1=float(C.effective_coupling(model, U, 1, isinstance(model, (rkm.BinaryRBM, rkm.ProbitRBM)), 0.1)[0]) if not isinstance(model, rkm.ProbitRBM) else float(Dz.effective_coupling(model, U, 1, True, 0.1)[0]),
               gain_h_cv=float(ch.gain_h().std() / ch.gain_h().mean()), gain_v_cv=float(ch.gain_v().std() / ch.gain_v().mean()))
    out["sigma_per_flip"] = ent["sigma_cv"] / out["flips_per_sweep"] if out["flips_per_sweep"] > 0 else float("nan")
    return out


def init_models(n_v, n_h, seed, S):
    return dict(paper=C.make_rkm(n_v, n_h, seed, "cpu", S), rbm_t=rkm.ProbitRBM(n_v, n_h, S["sigma0"], seed, S["beta_paper"], dtype=torch.float64),
                rbm_pcd=rkm.BinaryRBM(n_v, n_h, B.BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(n_h)), seed, dtype=torch.float64))


def cmd_rho(a):
    """(a) sigma at the init against the temperature ratio rho = sqrt(N_h / N_v) at N 400 (RHO_SHAPES), three init seeds, the three machines."""
    S = dict(B.SETTING); out = jload(ROOT / "rho_init.json") if (ROOT / "rho_init.json").exists() else {}
    for (n_v, n_h) in RHO_SHAPES:
        for seed in (0, 1, 2):
            for arm, m in init_models(n_v, n_h, seed, S).items():
                key = f"{n_v}x{n_h}_{arm}_s{seed}"
                if key in out:
                    continue
                t = time.time(); r = static_eval(m, n_v, n_h, seed); r.update(arm=arm, rho=math.sqrt(n_h / n_v), seconds=time.time() - t); out[key] = r
                print(key, f"rho {r['rho']:.2f} sigma/spin {r['sigma_per_spin']:.4e} +- {r['sigma_per_spin_se']:.1e} lin {r['sigma_lin_per_spin']:.3e} flips/sweep {r['flips_per_sweep']:.1f} sigma/flip {r['sigma_per_flip']:.3e} {r['seconds']:.0f}s", flush=True)
                jdump(out, ROOT / "rho_init.json")


def cmd_diag(a):
    """(c) the diagonal residual sigma at the init against N (DIAG_SIZES), three init seeds, the circuit and the matched RBM."""
    S = dict(B.SETTING); out = jload(ROOT / "diag_init.json") if (ROOT / "diag_init.json").exists() else {}
    for n in DIAG_SIZES:
        for seed in (0, 1, 2):
            for arm, m in init_models(n, n, seed, S).items():
                if arm == "rbm_pcd":
                    continue
                key = f"{n}x{n}_{arm}_s{seed}"
                if key in out:
                    continue
                t = time.time(); r = static_eval(m, n, n, seed); r.update(arm=arm, seconds=time.time() - t); out[key] = r
                print(key, f"sigma/spin {r['sigma_per_spin']:.4e} +- {r['sigma_per_spin_se']:.1e} lin {r['sigma_lin_per_spin']:.3e} nl {r['sigma_nl_per_spin']:.3e} gain cv {r['gain_h_cv']:.3f} {r['seconds']:.0f}s", flush=True)
                jdump(out, ROOT / "diag_init.json")


def cmd_endstate(a):
    """(b) every landed row at its init and at its end (spectra.npz: W_init, W_final, a, b): sigma, flips per sweep, sigma per flip, |m| along u1."""
    out = jload(ROOT / "endstate.json") if (ROOT / "endstate.json").exists() else {}
    for d in finished_rows():
        if d.name in out:
            continue
        cfg = jload(d / "config.json"); z = np.load(d / "spectra.npz")
        n_v, n_h, seed, arm = cfg["n_v"], cfg["nh"], cfg["seed"], cfg["arm"]
        S = dict(cfg["setting"]); models = init_models(n_v, n_h, seed, S)
        key = "paper" if arm.startswith("paper") else arm
        m = models[key]
        if arm.startswith("paper_q"):
            gq = torch.Generator().manual_seed(500000 + 7919 * seed + 17); m.set_quenched_offsets(float(cfg["sigma_q"]), gq)
        rec = dict(id=d.name, arm=arm, n_v=n_v, n_h=n_h, seed=seed)
        for state, Wk in (("init", "W_init"), ("end", "W_final")):
            m.W = torch.tensor(z[Wk], dtype=m.W.dtype)
            if state == "end":
                m.a = torch.tensor(z["a"], dtype=m.W.dtype); m.b = torch.tensor(z["b"], dtype=m.W.dtype)
            t = time.time(); r = static_eval(m, n_v, n_h, seed); r["seconds"] = time.time() - t; rec[state] = r
        rec["sigma_per_flip_end_over_init"] = rec["end"]["sigma_per_flip"] / rec["init"]["sigma_per_flip"] if rec["init"]["sigma_per_flip"] else None
        rec["flips_end_over_init"] = rec["end"]["flips_per_sweep"] / rec["init"]["flips_per_sweep"]
        rec["sigma_end_over_init"] = rec["end"]["sigma_per_spin"] / rec["init"]["sigma_per_spin"] if rec["init"]["sigma_per_spin"] else None
        out[d.name] = rec
        print(d.name, f"sigma end/init {rec['sigma_end_over_init']} flips end/init {rec['flips_end_over_init']:.3f} sigma/flip end/init {rec['sigma_per_flip_end_over_init']} mabs_v end {rec['end']['mabs_v']:.3f}", flush=True)
        jdump(out, ROOT / "endstate.json")


# ---------------------------------------------------------------------------------------------------------------------
# Part 2 rows
# ---------------------------------------------------------------------------------------------------------------------
def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    """The rows in the declared order, one line each: `run SHAPE ARM SEED`."""
    rows = []
    order = [("n200", [0, 1, 2]), ("n500", [0, 1]), ("n1000", [0, 1]), ("n500", [2]), ("n1000", [2]), ("n200", [3, 4])]
    for fam, seeds in order:
        for s in seeds:
            for shape in SHAPES:
                if family_of(shape) != fam:
                    continue
                for arm in ARMS:
                    rows.append(f"run {shape} {arm} {s}")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def finished_rows():
    out = []
    for p in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out.append(d)
    return out


def two_segment_fit(x, y, min_pts=4):
    """The best two-segment continuous linear fit of y against x (the breakpoint on the grid of x): slopes, breakpoint, residuals against one line."""
    o = np.argsort(x); x = np.asarray(x)[o]; y = np.asarray(y)[o]; n = x.size
    if n < 2 * min_pts:
        return None
    A1 = np.vstack([x, np.ones(n)]).T; c1, r1, *_ = np.linalg.lstsq(A1, y, rcond=None); ss1 = float(((A1 @ c1 - y) ** 2).sum())
    best = None
    for i in range(min_pts, n - min_pts):
        xb = x[i]
        A = np.vstack([np.ones(n), x - xb, np.maximum(x - xb, 0)]).T
        cc, _, _, _ = np.linalg.lstsq(A, y, rcond=None); ss = float(((A @ cc - y) ** 2).sum())
        if best is None or ss < best[0]:
            best = (ss, xb, cc)
    ss, xb, cc = best
    dof = max(n - 3, 1); s2 = ss / dof
    # standard error of the slope change from the design matrix
    A = np.vstack([np.ones(n), x - xb, np.maximum(x - xb, 0)]).T
    try:
        cov = s2 * np.linalg.inv(A.T @ A); se_change = math.sqrt(max(cov[2, 2], 0.0))
    except np.linalg.LinAlgError:
        se_change = float("nan")
    F = ((ss1 - ss) / 2) / s2 if s2 > 0 else float("inf")
    return dict(breakpoint=float(xb), slope_before=float(cc[1]), slope_after=float(cc[1] + cc[2]), slope_change=float(cc[2]), slope_change_se=se_change,
                z_change=float(cc[2] / se_change) if se_change > 0 else float("nan"), ss_two=ss, ss_one=ss1, F=float(F), n=int(n))


def first_local_peak(st, w, chi, inside, base_mult=3.0, drop=0.10):
    """The FIRST transition's chi peak inside the Bachtis window: the first local maximum of the 3-point-smoothed chi above base_mult x the base that is
    followed, before any higher value, by a decline of at least `drop` of its height (at N 200 the first peak's fall is shallow and the Bachtis window
    runs into the second rise, whose maximum peak_first then reports); the window's argmax when no such maximum exists. Returns the index into st or None."""
    idx = np.where(inside)[0]
    if idx.size < 5:
        return None
    y = chi[idx]; k = np.convolve(y, np.ones(3) / 3.0, mode="same"); k[0] = y[0]; k[-1] = y[-1]
    base = float(np.nanmedian(chi[:5]))
    for i in range(1, idx.size - 1):
        if k[i] >= k[i - 1] and k[i] > k[i + 1] and k[i] > base_mult * base:
            later = k[i + 1:]
            higher = np.where(later > k[i])[0]
            seg = later[: higher[0]] if higher.size else later
            if seg.size and seg.min() <= (1 - drop) * k[i]:
                return int(idx[i])
    return int(idx[int(np.nanargmax(y))])


def row_summary(d):
    M, cfg = C.load_run(d); dep = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    fin = np.isfinite(M["chi_u1"])
    st = M["step"][fin]; w = M["weff_u1"][fin]; chi = M["chi_u1"][fin] * cfg["n_v"]
    sig = M["sig_sigma_per_spin"][fin]; sig_se = M["sig_sigma_per_spin_se"][fin]
    lin = M["sig_sigma_lin_cv"][fin] / (cfg["n_v"] + cfg["nh"]); nl = M["sig_sigma_nl_cv"][fin] / (cfg["n_v"] + cfg["nh"])
    y = cur["u1"].get("chi_first"); inside = np.isfinite(y) if y is not None else np.zeros(st.size, dtype=bool)
    out = dict(id=d.name, shape=[k for k, v in SHAPES.items() if v == (cfg["dataset"], cfg["nh"])], dataset=cfg["dataset"], arm=cfg["arm"], n_v=cfg["n_v"], nh=cfg["nh"], N=cfg["N"], seed=cfg["seed"],
               steps=int(M["step"][-1]), seconds=float(M["t"][-1]), departures={b: v["step"] for b, v in dep.items()}, peak_first=pf,
               window=[int(st[inside][0]), int(st[inside][-1])] if inside.any() else None, n_chi=int(fin.sum()))
    i0 = 0; out["sigma_init"] = dict(step=int(st[i0]), w=float(w[i0]), sigma=float(sig[i0]), se=float(sig_se[i0]), lin=float(lin[i0]), nl=float(nl[i0]))
    out["sigma_end"] = dict(step=int(st[-1]), w=float(w[-1]), sigma=float(sig[-1]), se=float(sig_se[-1]), lin=float(lin[-1]), nl=float(nl[-1]))
    imax = int(np.nanargmax(sig)); out["sigma_max"] = dict(step=int(st[imax]), w=float(w[imax]), sigma=float(sig[imax]), se=float(sig_se[imax]))
    ifp = first_local_peak(st, w, chi, inside)
    if ifp is not None:
        out["first_peak"] = dict(step=int(st[ifp]), w=float(w[ifp]), chi=float(chi[ifp]), sigma=float(sig[ifp]), sigma_se=float(sig_se[ifp]), lin=float(lin[ifp]), nl=float(nl[ifp]),
                                 chih=float(M["chih_u1"][fin][ifp] * cfg["nh"]) if "chih_u1" in M else None, tau=float(M["tau_u1"][fin][ifp]))
    out["sigma_mean_z"] = float(np.nanmean(sig / np.where(sig_se > 0, sig_se, np.nan)))
    if pf:
        ip = int(np.where(st == pf["step_at_peak"])[0][0]) if (st == pf["step_at_peak"]).any() else None
        if ip is not None:
            out["sigma_at_chi_peak"] = dict(step=int(st[ip]), w=float(w[ip]), sigma=float(sig[ip]), se=float(sig_se[ip]), lin=float(lin[ip]), nl=float(nl[ip]))
        # the sigma curve inside and around the window (from the window's first point to 1.5x its length after the peak)
        if inside.any():
            a0 = int(np.where(inside)[0][0]); a1 = ifp if ifp is not None else int(np.where(inside)[0][-1]); a2 = min(st.size - 1, a1 + max((a1 - a0) // 2, 5))
            sel = slice(a0, a2 + 1)
            out["sigma_window_fit"] = two_segment_fit(w[sel], sig[sel])
            out["sigma_window_fit_vs_step"] = two_segment_fit(st[sel], sig[sel])
            js = sel.start + int(np.nanargmax(sig[sel])); out["sigma_max_in_window"] = dict(step=int(st[js]), w=float(w[js]), sigma=float(sig[js]), at_end_of_range=bool(js >= a2 - 1))
            out["chi_peak_w"] = pf.get("w_at_peak"); out["chi_peak_step"] = pf.get("step_at_peak")
    # the FDR series
    ff = np.isfinite(M.get("fdr_v_T_eff", np.full(M["step"].size, np.nan)))
    if ff.any():
        rows = []
        for i in np.where(ff)[0]:
            rows.append(dict(step=int(M["step"][i]), w=float(M["weff_u1"][i]), chi=float(M["chi_u1"][i] * cfg["n_v"]),
                             Tv=float(M["fdr_v_T_eff_beta_lin"][i]), Th=float(M["fdr_h_T_eff_beta_lin"][i]), Tv_w=float(M["fdr_v_T_eff_within_beta_lin"][i]), Th_w=float(M["fdr_h_T_eff_within_beta_lin"][i]),
                             ratio=float(M["fdr_h_T_eff"][i] / M["fdr_v_T_eff"][i]) if M["fdr_v_T_eff"][i] else float("nan"),
                             ratio_w=float(M["fdr_h_T_eff_within"][i] / M["fdr_v_T_eff_within"][i]) if M["fdr_v_T_eff_within"][i] else float("nan"),
                             lin_v=float(M["fdr_v_linearity"][i]), lin_h=float(M["fdr_h_linearity"][i]), Tv_se=float(M["fdr_v_T_eff_se"][i] * M["beta_lin_v"][i]), Th_se=float(M["fdr_h_T_eff_se"][i] * M["beta_lin_h"][i]),
                             sigma=float(M["sig_sigma_per_spin"][i])))
        out["fdr"] = rows
        para = [r for r in rows if r["w"] < 0.95]
        out["teff_paramagnetic"] = dict(n=len(para), Tv=float(np.mean([r["Tv"] for r in para])) if para else None, Th=float(np.mean([r["Th"] for r in para])) if para else None,
                                        ratio=float(np.mean([r["ratio"] for r in para])) if para else None, ratio_sd=float(np.std([r["ratio"] for r in para])) if para else None)
        orde = [r for r in rows if r["w"] > 1.2]
        out["teff_ordered"] = dict(n=len(orde), Tv_w=float(np.mean([r["Tv_w"] for r in orde])) if orde else None, Th_w=float(np.mean([r["Th_w"] for r in orde])) if orde else None,
                                   ratio_w=float(np.mean([r["ratio_w"] for r in orde])) if orde else None, Tv=float(np.mean([r["Tv"] for r in orde])) if orde else None, Th=float(np.mean([r["Th"] for r in orde])) if orde else None)
    out["_series"] = dict(step=st.tolist(), w=w.tolist(), chi=chi.tolist(), sigma=sig.tolist(), sigma_se=sig_se.tolist(), lin=lin.tolist(), nl=nl.tolist(), inside=inside.tolist(),
                          chih=(M["chih_u1"][fin] * cfg["nh"]).tolist() if "chih_u1" in M else None, tau=M["tau_u1"][fin].tolist(), gain_h_cv=M["gain_h_cv"][fin].tolist(), gain_v_cv=M["gain_v_cv"][fin].tolist(),
                          mabs=M["mabs_u1"][fin].tolist(), mabsh=M["mabsh_u1"][fin].tolist() if "mabsh_u1" in M else None,
                          flips=((M["sig_flip_h"][fin] * cfg["nh"] + M["sig_flip_v"][fin] * cfg["n_v"]).tolist() if "sig_flip_h" in M else None))
    # sigma against the ordering (amendment 2 b): the slope of sigma / sigma_init against m^2 along u1 (|m| in spin units, the recorded mabs_u1)
    m2 = (np.asarray(M["mabs_u1"][fin]) * math.sqrt(cfg["n_v"])) ** 2; s0 = sig[0]          # |m| along u1 in spin units (the recorded mabs is u.s / N_v)
    if s0 != 0 and np.isfinite(m2).sum() > 5:
        A = np.vstack([m2, np.ones_like(m2)]).T; cc, *_ = np.linalg.lstsq(A, sig / s0, rcond=None)
        out["sigma_vs_m2"] = dict(slope=float(cc[0]), intercept=float(cc[1]), corr=float(np.corrcoef(m2, sig / s0)[0, 1]) if m2.std() > 0 else float("nan"), m2_max=float(np.nanmax(m2)))
    if "sig_flip_h" in M:
        fl = np.asarray(M["sig_flip_h"][fin] * cfg["nh"] + M["sig_flip_v"][fin] * cfg["n_v"]); per_flip = sig * (cfg["n_v"] + cfg["nh"]) / np.where(fl > 0, fl, np.nan)
        out["per_flip"] = dict(init=float(per_flip[0]), end=float(per_flip[-1]), end_over_init=float(per_flip[-1] / per_flip[0]) if per_flip[0] else None, flips_init=float(fl[0]), flips_end=float(fl[-1]), flips_end_over_init=float(fl[-1] / fl[0]))
    return out


def gstats(vals):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None
    return dict(n=int(v.size), mean=float(v.mean()), sd=float(v.std(ddof=1)) if v.size > 1 else 0.0, se=float(v.std(ddof=1) / math.sqrt(v.size)) if v.size > 1 else 0.0, min=float(v.min()), max=float(v.max()))


def statics_summary():
    """Amendment 2's static evaluations: (a) sigma at the init against rho (rho_init.json) with the linear two-temperature form, (c) the diagonal residual
    against N (diag_init.json) with the power-law fit of the linearized part, (b) the end states (endstate.json): sigma, flips and sigma per flip, end over init."""
    out = {}
    if (ROOT / "rho_init.json").exists():
        d = jload(ROOT / "rho_init.json"); tab = {}
        for r in d.values():
            k = f"{r['n_v']}x{r['n_h']}_{r['arm']}"; tab.setdefault(k, dict(n_v=r["n_v"], n_h=r["n_h"], arm=r["arm"], rho=r["rho"], vals=[], flips=[], per_flip=[], lin=[]))
            tab[k]["vals"].append(r["sigma_per_spin"]); tab[k]["flips"].append(r["flips_per_sweep"]); tab[k]["per_flip"].append(r["sigma_per_flip"]); tab[k]["lin"].append(r["sigma_lin_per_spin"])
        for k, e in tab.items():
            rho = e["rho"]; e["linear_form"] = 0.1 * (rho + 1 / rho - 2) / (rho + 1 / rho)
            e["sigma"] = gstats(e["vals"]); e["flips_per_sweep"] = gstats(e["flips"]); e["sigma_per_flip"] = gstats(e["per_flip"]); e["sigma_lin"] = gstats(e["lin"])
            e["ratio_to_linear"] = e["sigma"]["mean"] / e["linear_form"] if e["linear_form"] > 0 else None
            for kk in ("vals", "flips", "per_flip", "lin"):
                del e[kk]
        out["rho"] = tab
    if (ROOT / "diag_init.json").exists():
        d = jload(ROOT / "diag_init.json"); tab = {}
        for r in d.values():
            k = f"{r['n_v']}_{r['arm']}"; tab.setdefault(k, dict(N=r["n_v"], arm=r["arm"], vals=[], lin=[], nl=[]))
            tab[k]["vals"].append(r["sigma_per_spin"]); tab[k]["lin"].append(r["sigma_lin_per_spin"]); tab[k]["nl"].append(r["sigma_nl_per_spin"])
        for k, e in tab.items():
            e["sigma"] = gstats(e["vals"]); e["sigma_lin"] = gstats(e["lin"]); e["sigma_nl"] = gstats(e["nl"]); e["predicted_lin"] = 0.042 / e["N"]
            for kk in ("vals", "lin", "nl"):
                del e[kk]
        pts = [(e["N"], e["sigma_lin"]["mean"]) for e in tab.values() if e["arm"] == "paper" and e["sigma_lin"]["mean"] > 0]
        if len(pts) >= 3:
            x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts]); A = np.vstack([x, np.ones_like(x)]).T; cc, res, *_ = np.linalg.lstsq(A, y, rcond=None)
            out["diag_fit"] = dict(exponent=float(cc[0]), log_c=float(cc[1]), c=float(math.exp(cc[1])), n=len(pts))
        out["diag"] = tab
    if (ROOT / "endstate.json").exists():
        d = jload(ROOT / "endstate.json"); tab = {}
        for r in d.values():
            k = f"{r['n_v']}_{r['n_h']}_{r['arm']}"; tab.setdefault(k, dict(n_v=r["n_v"], nh=r["n_h"], arm=r["arm"], seeds=[], s=[], f=[], pf=[], m=[], mh=[]))
            tab[k]["seeds"].append(r["seed"]); tab[k]["s"].append(r["sigma_end_over_init"]); tab[k]["f"].append(r["flips_end_over_init"]); tab[k]["pf"].append(r["sigma_per_flip_end_over_init"])
            tab[k]["m"].append(r["end"]["mabs_v"]); tab[k]["mh"].append(r["end"]["mabs_h"])
        for k, e in tab.items():
            e["sigma_end_over_init"] = gstats(e["s"]); e["flips_end_over_init"] = gstats(e["f"]); e["per_flip_end_over_init"] = gstats(e["pf"]); e["mabs_v_end"] = gstats(e["m"]); e["mabs_h_end"] = gstats(e["mh"])
            for kk in ("s", "f", "pf", "m", "mh"):
                del e[kk]
        out["endstate"] = tab
    return out


def cmd_analyze(a):
    rows = [row_summary(d) for d in finished_rows()]
    table = {}
    for r in rows:
        key = f"{r['n_v']}_{r['nh']}_{r['arm']}"
        table.setdefault(key, dict(n_v=r["n_v"], nh=r["nh"], N=r["N"], arm=r["arm"], rows=[]))["rows"].append(r)
    summary = {}
    for key, e in table.items():
        rs = e["rows"]; s = dict(n_v=e["n_v"], nh=e["nh"], N=e["N"], arm=e["arm"], n=len(rs), seeds=[r["seed"] for r in rs])
        s["sigma_init"] = gstats([r["sigma_init"]["sigma"] for r in rs]); s["sigma_init_lin"] = gstats([r["sigma_init"]["lin"] for r in rs]); s["sigma_init_nl"] = gstats([r["sigma_init"]["nl"] for r in rs])
        s["sigma_end"] = gstats([r["sigma_end"]["sigma"] for r in rs]); s["sigma_max"] = gstats([r["sigma_max"]["sigma"] for r in rs])
        s["sigma_max_w"] = gstats([r["sigma_max"]["w"] for r in rs]); s["sigma_mean_z"] = gstats([r["sigma_mean_z"] for r in rs])
        s["sigma_at_chi_peak"] = gstats([r["sigma_at_chi_peak"]["sigma"] for r in rs if "sigma_at_chi_peak" in r])
        s["chi_peak"] = gstats([r["peak_first"]["chi_peak"] for r in rs if r["peak_first"]]); s["chi_peak_w"] = gstats([r["peak_first"]["w_at_peak"] for r in rs if r["peak_first"]])
        s["chi_peak_step"] = gstats([r["peak_first"]["step_at_peak"] for r in rs if r["peak_first"]])
        s["first_peak_w"] = gstats([r["first_peak"]["w"] for r in rs if r.get("first_peak")]); s["first_peak_chi"] = gstats([r["first_peak"]["chi"] for r in rs if r.get("first_peak")])
        s["first_peak_step"] = gstats([r["first_peak"]["step"] for r in rs if r.get("first_peak")]); s["sigma_at_first_peak"] = gstats([r["first_peak"]["sigma"] for r in rs if r.get("first_peak")])
        s["sigma_ratio_first_peak_over_init"] = gstats([r["first_peak"]["sigma"] / r["sigma_init"]["sigma"] for r in rs if r.get("first_peak") and r["sigma_init"]["sigma"]])
        fits = [r["sigma_window_fit"] for r in rs if r.get("sigma_window_fit")]
        s["kink"] = dict(n=len(fits), breakpoint=gstats([f["breakpoint"] for f in fits]), slope_before=gstats([f["slope_before"] for f in fits]), slope_after=gstats([f["slope_after"] for f in fits]),
                         z_change=gstats([f["z_change"] for f in fits]), n_significant=int(sum(1 for f in fits if abs(f["z_change"]) > 3)),
                         n_max_inside=int(sum(1 for r in rs if r.get("sigma_max_in_window") and not r["sigma_max_in_window"]["at_end_of_range"])))
        s["teff_para"] = dict(Tv=gstats([r["teff_paramagnetic"]["Tv"] for r in rs if r.get("teff_paramagnetic")]), Th=gstats([r["teff_paramagnetic"]["Th"] for r in rs if r.get("teff_paramagnetic")]),
                              ratio=gstats([r["teff_paramagnetic"]["ratio"] for r in rs if r.get("teff_paramagnetic")]))
        s["teff_ord"] = dict(Tv_w=gstats([r["teff_ordered"]["Tv_w"] for r in rs if r.get("teff_ordered")]), Th_w=gstats([r["teff_ordered"]["Th_w"] for r in rs if r.get("teff_ordered")]),
                             ratio_w=gstats([r["teff_ordered"]["ratio_w"] for r in rs if r.get("teff_ordered")]))
        s["predicted_T_ratio"] = math.sqrt(e["n_v"] / e["nh"])
        summary[key] = s
    for key, e in table.items():
        rs = e["rows"]; s = summary[key]
        s["sigma_vs_m2_slope"] = gstats([r["sigma_vs_m2"]["slope"] for r in rs if r.get("sigma_vs_m2")]); s["sigma_vs_m2_corr"] = gstats([r["sigma_vs_m2"]["corr"] for r in rs if r.get("sigma_vs_m2")])
        s["per_flip_end_over_init"] = gstats([r["per_flip"]["end_over_init"] for r in rs if r.get("per_flip")]); s["flips_end_over_init"] = gstats([r["per_flip"]["flips_end_over_init"] for r in rs if r.get("per_flip")])
    out = dict(analyzed_at=utcnow(), summary=summary, rows=[{k: v for k, v in r.items() if k != "_series"} for r in rows], statics=statics_summary())
    jdump(out, ROOT / "analysis.json")
    jdump(dict(rows={r["id"]: r["_series"] for r in rows}), ROOT / "series.json")
    # part 1 table
    p1 = {}
    for p in sorted((ROOT / "part1").glob("*.json")):
        rec = jload(p); key = p.stem
        p1[key] = {}; seen_c = set()
        for w, pt in sorted(rec["points"].items(), key=lambda kv: float(kv[0])):
            if round(pt["c"], 6) in seen_c:           # targets under the init's w_eff all map to c = 0: keep one
                continue
            seen_c.add(round(pt["c"], 6))
            p1[key][w] = dict(c=pt["c"], weff_shared=pt["weff_shared"], weff_circuit=pt["weff_circuit"],
                              **{f"{n}_{q}": pt["machines"][n][q] for n in pt["machines"] for q in ("sigma_per_spin", "sigma_lin", "sigma_nl", "tv_AB", "dE_h") if q in pt["machines"][n]},
                              **{f"{n}_current": pt["machines"][n].get("current") for n in pt["machines"]},
                              **{f"{n}_klH": pt["machines"][n]["fit_B"]["kl_over_H"] for n in pt["machines"]},
                              **{f"{n}_Tratio": pt["machines"][n]["T_ratio_h_over_v"] for n in pt["machines"]},
                              **{f"{n}_Tv_bl": pt["machines"][n]["fdr_v"]["T_eff_beta_lin"] for n in pt["machines"]},
                              **{f"{n}_Th_bl": pt["machines"][n]["fdr_h"]["T_eff_beta_lin"] for n in pt["machines"]},
                              **{f"{n}_chi_v": pt["machines"][n]["fdr_v"]["chi"] for n in pt["machines"]},
                              **{f"{n}_chi_h": pt["machines"][n]["fdr_h"]["chi"] for n in pt["machines"]})
    jdump(p1, ROOT / "part1_table.json")
    write_tables(out, p1)
    print(json.dumps({k: dict(n=v["n"], sigma_init=v["sigma_init"], sigma_max=v["sigma_max"], chi_peak_w=v["chi_peak_w"], kink=dict(n_sig=v["kink"]["n_significant"], n_max_inside=v["kink"]["n_max_inside"]), teff_para=v["teff_para"]["ratio"], pred=v["predicted_T_ratio"]) for k, v in summary.items()}, indent=1, default=str))


def f3(x, fmt="{:.3g}"):
    if x is None:
        return "-"
    if isinstance(x, dict):
        return fmt.format(x["mean"]) + (f" ({x['min']:.3g} to {x['max']:.3g}, n {x['n']})" if x["n"] > 1 else f" (n 1)")
    return fmt.format(x)


def write_tables(an, p1):
    L = ["# Tables (task clln-e4-rkm-noneq)", "", "## Part 2: training rows (analysis.json)", "",
         "sigma in nats per sweep per spin (control-variate estimate); T ratios are T_eff(h) / T_eff(v) in the shared energy units; 'kink' the two-segment fit of sigma against w_eff inside and after the first-transition window.", "",
         "| N_v | N_h | arm | n | sigma init | sigma at chi peak | sigma max (w) | sigma end | chi peak (w) | kink: breakpoint, slope before / after, n |z|>3, n max inside | T_h/T_v para (pred) | T_v beta, T_h beta para | T_h/T_v ordered (within) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(an["summary"], key=lambda k: (an["summary"][k]["N"], an["summary"][k]["n_v"], an["summary"][k]["arm"])):
        s = an["summary"][key]; k = s["kink"]
        L.append(f"| {s['n_v']} | {s['nh']} | {s['arm']} | {s['n']} | {f3(s['sigma_init'])} | {f3(s['sigma_at_chi_peak'])} | {f3(s['sigma_max'])} ({f3(s['sigma_max_w'])}) | {f3(s['sigma_end'])} | {f3(s['chi_peak'])} ({f3(s['chi_peak_w'])}) | "
                 f"{f3(k['breakpoint'])}, {f3(k['slope_before'])} / {f3(k['slope_after'])}, {k['n_significant']} of {k['n']}, {k['n_max_inside']} | {f3(s['teff_para']['ratio'])} ({s['predicted_T_ratio']:.2f}) | {f3(s['teff_para']['Tv'])}, {f3(s['teff_para']['Th'])} | {f3(s['teff_ord']['ratio_w'])} |")
    st = an.get("statics", {})
    if st.get("rho"):
        L += ["", "## Amendment 2 (a): sigma at the init against the temperature ratio at N 400 (rho_init.json; 3 init seeds, 128 chains x 300 sweeps from random rows)", "",
              "| N_v | N_h | rho | machine | sigma per spin | linear form beta (rho + 1/rho - 2)/(rho + 1/rho) | ratio | flips per sweep | sigma per flip |", "|---|---|---|---|---|---|---|---|---|"]
        for k, e in sorted(st["rho"].items(), key=lambda kv: (kv[1]["rho"], kv[1]["n_v"], kv[1]["arm"])):
            L.append(f"| {e['n_v']} | {e['n_h']} | {e['rho']:.2f} | {e['arm']} | {f3(e['sigma'], '{:.3e}')} | {e['linear_form']:.3e} | {f3(e['ratio_to_linear'], '{:.2f}')} | {f3(e['flips_per_sweep'], '{:.0f}')} | {f3(e['sigma_per_flip'], '{:.3e}')} |")
    if st.get("diag"):
        L += ["", "## Amendment 2 (c): the diagonal residual at the init against N (diag_init.json)", "", "| N | machine | sigma per spin | linearized part (per-node normalization) | predicted 0.042 / N | nonlinear part (probit) |", "|---|---|---|---|---|---|"]
        for k, e in sorted(st["diag"].items(), key=lambda kv: (kv[1]["N"], kv[1]["arm"])):
            L.append(f"| {e['N']} | {e['arm']} | {f3(e['sigma'], '{:.3e}')} | {f3(e['sigma_lin'], '{:.3e}')} | {e['predicted_lin']:.3e} | {f3(e['sigma_nl'], '{:.3e}')} |")
        if st.get("diag_fit"):
            L.append(f"\nPower law of the circuit's linearized part: sigma_lin = {st['diag_fit']['c']:.3g} N^{st['diag_fit']['exponent']:.3f} over {st['diag_fit']['n']} sizes (declared: exponent between -0.9 and -1.1, c 0.042).")
    if st.get("endstate"):
        L += ["", "## Amendment 2 (b): the end state against the init of every landed row (endstate.json): sigma, flips per sweep and sigma per flip, end over init; |m| along u1 at the end", "",
              "| N_v | N_h | arm | n | sigma end/init | flips end/init | sigma per flip end/init | mabs_v end | mabs_h end |", "|---|---|---|---|---|---|---|---|---|"]
        for k, e in sorted(st["endstate"].items(), key=lambda kv: (kv[1]["n_v"] * kv[1]["nh"], kv[1]["n_v"], kv[1]["arm"])):
            if e["arm"] == "rbm_pcd":
                continue
            L.append(f"| {e['n_v']} | {e['nh']} | {e['arm']} | {len(e['seeds'])} | {f3(e['sigma_end_over_init'])} | {f3(e['flips_end_over_init'])} | {f3(e['per_flip_end_over_init'])} | {f3(e['mabs_v_end'])} | {f3(e['mabs_h_end'])} |")
    L += ["", "## Part 1: exact small instances (part1_table.json)", "", "sigma per spin per sweep (exact); kl/H the KL distance of pi_B to the best bipartite Boltzmann fit over H(pi_B); current the total half-step current per sweep; T ratio T_eff(h)/T_eff(v).", ""]
    for key in sorted(p1):
        L += [f"### {key}", "", "| w_shared | c | w_circuit | sigma rbm | sigma rbm_2t | sigma rbm_t | sigma circuit | circuit lin / nl | kl/H rbm_2t | kl/H rbm_t | kl/H circuit | current rbm_2t | current circuit | T ratio rbm_2t | T ratio rbm_t | T ratio circuit | chi_v circuit | chi_h circuit |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for w in sorted(p1[key], key=float):
            r = p1[key][w]
            L.append(f"| {r['weff_shared']:.3f} | {r['c']:.2f} | {r['weff_circuit']:.3f} | {r['rbm_sigma_per_spin']:.2e} | {r['rbm_2t_sigma_per_spin']:.3e} | {r['rbm_t_sigma_per_spin']:.3e} | {r['circuit_sigma_per_spin']:.3e} | {r['circuit_sigma_lin']:.2e} / {r['circuit_sigma_nl']:.2e} | "
                     f"{r['rbm_2t_klH']:.2e} | {r['rbm_t_klH']:.2e} | {r['circuit_klH']:.2e} | {f3(r.get('rbm_2t_current'))} | {f3(r.get('circuit_current'))} | {f3(r['rbm_2t_Tratio'])} | {f3(r['rbm_t_Tratio'])} | {f3(r['circuit_Tratio'])} | {r['circuit_chi_v']:.2f} | {r['circuit_chi_h']:.2f} |")
        L.append("")
    (ROOT / "tables.md").write_text("\n".join(L))


def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(parents=True, exist_ok=True)
    an = jload(ROOT / "analysis.json"); ser = jload(ROOT / "series.json")["rows"]
    rows = an["rows"]
    colors = {"paper": "C3", "rbm_pcd": "C0", "rbm_t": "C2", "paper_q0p1": "C1", "paper_q1": "C5"}
    fams = sorted({family_of(r["shape"][0]) for r in rows if r["shape"]})
    for fam in fams:
        shapes = [k for k in SHAPES if family_of(k) == fam]
        fig, axes = plt.subplots(3, len(shapes), figsize=(5 * len(shapes), 11), squeeze=False)
        for j, shape in enumerate(shapes):
            ds, nh = SHAPES[shape]
            for r in rows:
                if not r["shape"] or r["shape"][0] != shape:
                    continue
                s = ser[r["id"]]; c = colors[r["arm"]]; lab = r["arm"] if r["seed"] == 0 else None
                w = np.array(s["w"]); st = np.array(s["step"])
                axes[0, j].plot(st, np.array(s["chi"]), color=c, alpha=0.7, label=lab)
                axes[1, j].plot(st, np.array(s["sigma"]), color=c, alpha=0.7, label=lab)
                if r["arm"] != "rbm_pcd":
                    axes[1, j].plot(st, np.array(s["lin"]), color=c, alpha=0.4, ls="--")
                if r.get("fdr"):
                    f = r["fdr"]; axes[2, j].plot([x["step"] for x in f], [x["ratio_w"] for x in f], color=c, alpha=0.7, marker="o", ms=3, label=lab)
                    rho = 1.0 if r["arm"] == "rbm_pcd" else math.sqrt(r["nh"] / r["n_v"]); g = np.array([x["w"] for x in f]) ** 2
                    axes[2, j].plot([x["step"] for x in f], (1 + g * rho) / (rho + g), color=c, alpha=0.5, ls="--", lw=1)
                if r.get("first_peak"):
                    for ax in axes[:, j]:
                        ax.axvline(r["first_peak"]["step"], color=c, alpha=0.35, lw=1.2, ls="-.")
                if r.get("chi_peak_step"):
                    for ax in axes[:, j]:
                        ax.axvline(r["chi_peak_step"], color=c, alpha=0.2, lw=0.8)
            n_v = C.DATASETS[ds]["n_v"]
            axes[0, j].set_title(f"{shape}: (N_v, N_h) = ({n_v}, {nh})"); axes[0, j].set_ylabel("chi along u1 (var of u1.s)"); axes[0, j].set_yscale("log")
            axes[1, j].set_ylabel("sigma per sweep per spin (nats); dashed: linearized part"); axes[1, j].set_yscale("symlog", linthresh=1e-4)
            axes[2, j].set_ylabel("T_eff(h) / T_eff(v), within-chain; dashed: (1 + g rho) / (rho + g)"); axes[2, j].axhline(math.sqrt(n_v / nh), color="k", ls=":", lw=0.8); axes[2, j].set_yscale("log"); axes[2, j].set_ylim(0.2, 5)
            axes[2, j].set_xlabel("update")
            for ax in axes[:, j]:
                ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / f"part2_{fam}.png", dpi=110); plt.close(fig)
    # sigma against w_eff with the chi peak per shape (circuit and rbm_t), all realizations
    fig, axes = plt.subplots(1, len(fams), figsize=(6 * len(fams), 4.5), squeeze=False)
    for i, fam in enumerate(fams):
        ax = axes[0, i]
        for shape in [k for k in SHAPES if family_of(k) == fam]:
            for r in rows:
                if not r["shape"] or r["shape"][0] != shape or r["arm"] != "paper":
                    continue
                s = ser[r["id"]]; w = np.array(s["w"]); sg = np.array(s["sigma"]); ins = np.array(s["inside"], dtype=bool)
                ls = {"a": "-", "d": "--", "b": ":"}[shape.split("_")[1]]
                ax.plot(w, sg, ls=ls, alpha=0.6, label=f"{shape} s{r['seed']}" if r["seed"] == 0 else None)
                if ins.any():
                    ax.plot(w[ins], sg[ins], ls=ls, lw=2.5, alpha=0.9)
        ax.set_xlabel("w_eff along u1"); ax.set_ylabel("circuit sigma per sweep per spin"); ax.set_title(f"{fam}: thick = inside the first-transition window"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_sigma_vs_weff.png", dpi=110); plt.close(fig)
    # amendment 2 statics: sigma against rho, the diagonal residual against N, sigma against |m| and the per-flip reading
    st = an.get("statics", {})
    if st:
        fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))
        if st.get("rho"):
            for arm, c in (("paper", "C3"), ("rbm_t", "C2"), ("rbm_pcd", "C0")):
                pts = sorted([(e["rho"], e["sigma"]["mean"], e["sigma"]["min"], e["sigma"]["max"]) for e in st["rho"].values() if e["arm"] == arm])
                axes[0].errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[[p[1] - p[2] for p in pts], [p[3] - p[1] for p in pts]], marker="o", ms=4, color=c, label=arm)
            rr = np.logspace(-0.7, 1.3, 100); axes[0].plot(rr, 0.1 * (rr + 1 / rr - 2) / (rr + 1 / rr), "k--", lw=1, label="linear form 0.1 (rho + 1/rho - 2)/(rho + 1/rho)")
            axes[0].set_xscale("log"); axes[0].set_xlabel("rho = sqrt(N_h / N_v) at N 400"); axes[0].set_ylabel("sigma per sweep per spin at the init"); axes[0].legend(fontsize=7); axes[0].set_title("(a) sigma at the init against the temperature ratio", fontsize=9)
        if st.get("diag"):
            for arm, c in (("paper", "C3"), ("rbm_t", "C2")):
                pts = sorted([(e["N"], e["sigma"]["mean"], e["sigma_lin"]["mean"], e["sigma_nl"]["mean"]) for e in st["diag"].values() if e["arm"] == arm])
                axes[1].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=c, label=f"{arm} total")
                if arm == "paper":
                    axes[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="s", ls="--", color=c, label="circuit linearized (normalization)")
                    axes[1].plot([p[0] for p in pts], [p[3] for p in pts], marker="^", ls=":", color=c, label="circuit nonlinear (probit)")
            nn = np.array([200, 4000]); axes[1].plot(nn, 0.042 / nn, "k--", lw=1, label="declared 0.042 / N")
            axes[1].set_xscale("log"); axes[1].set_yscale("log"); axes[1].set_xlabel("N (diagonal)"); axes[1].set_ylabel("sigma per sweep per spin at the init"); axes[1].legend(fontsize=7); axes[1].set_title("(c) the diagonal residual against N", fontsize=9)
        # (b) sigma / sigma_init against m^2 along u1, every circuit row
        for r in rows:
            if r["arm"] not in ("paper", "rbm_t") or not r["shape"]:
                continue
            sr = ser[r["id"]]; m2 = (np.array(sr["mabs"]) * math.sqrt(r["n_v"])) ** 2; sg = np.array(sr["sigma"]); s0 = sg[0]
            if s0 <= 0:
                continue
            off = r["n_v"] != r["nh"]
            axes[2].plot(m2, sg / s0, ".", ms=2, alpha=0.5, color=("C3" if r["arm"] == "paper" else "C2") if off else ("C1" if r["arm"] == "paper" else "C4"))
        axes[2].set_xlabel("m^2 along u1 (visible, spin units)"); axes[2].set_ylabel("sigma / sigma(init)"); axes[2].set_yscale("log"); axes[2].set_title("(b) sigma against the ordering\noff-diagonal: red circuit, green rbm_t; diagonal: orange circuit, purple rbm_t", fontsize=9)
        if st.get("endstate"):
            for arm, c in (("paper", "C3"), ("rbm_t", "C2")):
                pts = [(e["flips_end_over_init"]["mean"], e["sigma_end_over_init"]["mean"], e["n_v"] == e["nh"]) for e in st["endstate"].values() if e["arm"] == arm and e["sigma_end_over_init"]]
                axes[3].plot([p[0] for p in pts if not p[2]], [p[1] for p in pts if not p[2]], "o", color=c, label=f"{arm} off-diagonal")
                axes[3].plot([p[0] for p in pts if p[2]], [p[1] for p in pts if p[2]], "s", color=c, mfc="none", label=f"{arm} diagonal")
            xx = np.linspace(0.3, 1.1, 10); axes[3].plot(xx, xx, "k--", lw=1, label="sigma falls as the flips (per-flip unchanged)")
            axes[3].set_xlabel("flips per sweep, end / init"); axes[3].set_ylabel("sigma, end / init"); axes[3].set_yscale("log"); axes[3].legend(fontsize=7); axes[3].set_title("(b) end over init: sigma against the flips per sweep", fontsize=9)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "amendment2_statics.png", dpi=110); plt.close(fig)
    # part 1
    p1 = jload(ROOT / "part1_table.json") if (ROOT / "part1_table.json").exists() else {}
    if p1:
        keys = sorted([k for k in p1 if k.endswith("_s0")], key=lambda k: (int(k.split("x")[0]), k))
        fig, axes = plt.subplots(3, len(keys), figsize=(4.2 * len(keys), 11), squeeze=False)
        for j, key in enumerate(keys):
            ws = sorted(p1[key], key=float); r = [p1[key][w] for w in ws]; x = [q["weff_shared"] for q in r]
            for n, c in (("rbm", "C0"), ("rbm_2t", "C1"), ("rbm_t", "C2"), ("circuit", "C3")):
                axes[0, j].plot(x, [q[f"{n}_sigma_per_spin"] for q in r], marker="o", ms=3, color=c, label=n)
                axes[1, j].plot(x, [q[f"{n}_klH"] for q in r], marker="o", ms=3, color=c, label=n)
                axes[2, j].plot(x, [q[f"{n}_chi_v"] for q in r], marker="o", ms=3, color=c, label=n + " chi_v"); axes[2, j].plot(x, [q[f"{n}_chi_h"] for q in r], marker="x", ms=3, color=c, ls="--")
            axes[0, j].set_title(key); axes[0, j].set_ylabel("sigma per spin (exact)"); axes[0, j].set_yscale("symlog", linthresh=1e-6)
            axes[1, j].set_ylabel("KL(pi_B || Boltzmann fit) / H"); axes[1, j].set_yscale("symlog", linthresh=1e-8)
            axes[2, j].set_ylabel("chi_v (o), chi_h (x)"); axes[2, j].set_xlabel("shared w_eff along u1")
            for ax in axes[:, j]:
                ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_exact.png", dpi=110); plt.close(fig)
    print("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_noneq_agent",
             task="clln-edges E4 (task clln-e4-rkm-noneq): the non-equilibrium character of the binarized Kirchhoff machine (entropy production, currents, per-layer FDR); CPU only, single-thread torch lanes on logical cores 12, 13, 14, no GPU process",
             proc_pattern="e4_rkm_noneq.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8, note="the standing direction (2026-10-27): the RKM experiments outrank every other job; this task holds cores 12, 13, 14, 0, 3, 5, 28, 29 (coordinator grants 002 and 003, 2026-10-27; core 2 released, its sibling 18 feeds the effort 2 GPU job); no pace rule (the replica's pace logged read-only)"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM question (what kind of phase transition a two-temperature learning machine has); rows costed in results/e4_rkm_noneq/bench.json")
    jdump(d, COORD); print("coord", COORD)


def cmd_status(a):
    done = finished_rows(); live = [p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" not in open(p).read()]
    print(f"done {len(done)} live {len(live)} {live}")


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["n200_d", "n500_a", "n1000_a"]); p.add_argument("--arms", nargs="+", default=list(ARMS)); p.add_argument("--n-upd", type=int, default=20)
    sub.add_parser("declare")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default="")
    sub.add_parser("part0")
    p = sub.add_parser("part1"); p.add_argument("--shapes", nargs="*"); p.add_argument("--seeds", nargs="*", type=int); p.add_argument("--points", nargs="*", type=float); p.add_argument("--currents", action="store_true")
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", required=True); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int); p.add_argument("--tag", default=""); p.add_argument("--fresh", action="store_true")
    sub.add_parser("queue"); sub.add_parser("analyze"); sub.add_parser("figures"); sub.add_parser("status")
    sub.add_parser("rho"); sub.add_parser("diag"); sub.add_parser("endstate")
    p = sub.add_parser("coord"); p.add_argument("--cores", type=int, default=3)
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
