"""Task clln-e4-rkm-mnist-law: does the heat law of the binarized Kirchhoff machine hold on REAL data where many modes order, and does the
dissipation count the learned features there (RESEARCH_PLAN.md effort 4 Q4 / E-F 2026-10-28: "the entropy production thread and
dissipation per flip thread ... keep progressing on it").

What is reused. The collapse scout's MNIST path (experiments/e4_rkm_collapse.py: binarized MNIST 7x7 and 14x14, the class-balanced 6000-image
subset, the circuit's PCD-1 product rule at the scout's sized rate 1.275e-5 and its 30000-update budget) and training loop (through the
Bachtis, disorder and non-equilibrium drivers, whose `install()` chain moves every root to this task's), the non-equilibrium library's recording
chain and entropy estimator (clln_edges/rkm_noneq.py: run_chain, entropy_summary with the control variate, the flip fractions), the matched
probit RBM (rkm.ProbitRBM) and the dissipation-theory scout's law functions (experiments/e4_rkm_dissip_theory.py: coefficients, fit_k) and
second-onset predictor (e4_rkm_dissip_theory_reader.second_onset_pred, generalized here to mode k under the earlier modes' frozen fractions).

What is added at every chi checkpoint (`Run.chi_and_tau`): the per-chain time means <v>_c, <h>_c of the 128 recording chains over the sweeps after
the burn-in (run_chain(chain_means_from=)), from which: the ORDERED ENERGY of every singular pair k of the current W, e_k = < (u_k . <v>_c)(v_k . <h>_c) >_c
/ sqrt(N_v N_h) (sign-aware; the planted rows' convention m_k m_kh = <|u_k . <v>_c|>_c <|v_k . <h>_c|>_c / sqrt(N_v N_h) is stored beside it as eabs_k),
the total ordered energy over ALL min(N_v, N_h) pairs e_tot and over the top eight e_top8, the exact per-layer frozen fractions q_v = <|<v>_c|^2>_c / N_v
and q_h (U is a complete basis of R^N_v on these shapes, so sum_k (u_k . <v>_c)^2 = |<v>_c|^2 exactly) and the spin-weighted frozen fraction
f_exact = (N_v q_v + N_h q_h) / (N_v + N_h) beside the top-eight form f_top8 of the planted rows; the Bachtis susceptibility chi_k = var(u_k . v)
(the paramagnet 1) and its connected form along the top eight left singular vectors and the top eight right ones on the hidden layer; w_eff of
the top eight; the entropy production per sweep (the control-variate estimator, its linearized part, its two halves, the heat <Delta E_h>) and
the flips per sweep. The circuit arm is `paper`; the one-temperature control is `rbm_1t`: rkm.ProbitRBM with set_betas(beta sqrt(N_v / N_h),
beta sqrt(N_h / N_v)), under which the two probit gains are EQUAL, g_h = g_v = sqrt(beta) / (sigma0 sqrt(2/pi) (N_v N_h)^(1/4)), and the two-sweep
loop gain (w_eff along every direction) equals the matched RBM's and the circuit's init (beta_h beta_v = beta^2); its entropy production is the
probit comparator's residual (two probit conditionals on one linear field have no joint law, Part R) and nothing else.

Commands (results under results/e4_rkm_mnist_law/):
  bench      a 200-update row per shape and arm with chi every 10 (the cost per update and per checkpoint)
  declare / amend
  run        one row: --shape S --arm A --seed k
  rows       the declared row list (the lanes' file)
  analyze    Parts 1 to 3 (analysis.json, tables.md); figures; coord; status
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
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_mnist_law"
ROOT = results_dir(EXP)
COLLAPSE_ROOT = results_dir("e4_rkm_collapse")
COORD = Path("coord/clln_edges_rkm_mnist_law_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

SHAPES = {"m7_h196": ("mnist7", 196), "m7_h784": ("mnist7", 784), "m14_h196": ("mnist14", 196), "m14_h784": ("mnist14", 784),
          "m7_h49": ("mnist7", 49), "m14_h49": ("mnist14", 49)}          # the last two by amendment 2: (196, 196) is the diagonal, where the two-temperature heat vanishes
ARMS = ("paper", "rbm_1t")
NEW_ARMS = {"rbm_1t": dict(model="rbm_t", rule="local", one_temp=True)}
SEEDS = {"paper": [0, 1, 2], "rbm_1t": [0]}
N_PAIRS = 8                     # the tracked singular pairs (ordered energies, chi, w_eff)
STEPS = 30000                   # the collapse scout's MNIST budget
# the chi cadence: dense through the mean mode's transition (inside the first 100 updates at the scout's rate on MNIST), then through the
# covariance modes' onsets (2000 to 17000 updates on these shapes in the collapse scout's rows), thinning after
CHI_SCHEDULE = [(100, 2), (300, 5), (1000, 10), (3000, 25), (12000, 50), (20000, 100), (30000, 250)]
CUT_ORDER = ["m14_h784 seed 2", "m7_h784 seed 2", "m14_h196 seed 2", "m7_h196 seed 2"]
_ORIG = {}


def install():
    """The non-equilibrium driver's machinery (and the scouts' under it) moved to this task's root; the one-temperature probit arm registered."""
    if _ORIG:
        return
    NQ.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, ARMS=dict(C.ARMS))
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT
    C.ARMS.update(NEW_ARMS)


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    NQ.restore()


def shape_of(name):
    return SHAPES[name]


def shape_name(dataset, nh):
    for k, v in SHAPES.items():
        if v == (dataset, nh):
            return k
    raise KeyError((dataset, nh))


def get_rates():
    """The collapse scout's sized rate (results/e4_rkm_collapse/rates.json, 1.275e-5 on every dataset) on the circuit and, W being in the circuit's
    units, on the one-temperature probit control (the disorder scout's convention for rbm_t)."""
    cr = jload(COLLAPSE_ROOT / "rates.json")
    return {ds: {arm: cr[ds]["paper"] for arm in ARMS} for ds in ("mnist7", "mnist14")}


def run_setting(dataset, nh, steps=STEPS, chi_schedule=None):
    S = dict(B.SETTING); S["sizes"] = {ds: sorted({n for d, n in SHAPES.values() if d == ds}) for ds in ("mnist7", "mnist14")}
    S["chi_schedule"] = [tuple(x) for x in (chi_schedule or CHI_SCHEDULE)]; S["steps"] = S["steps_mnist"] = int(steps); S["chi_every"] = 10 ** 9
    S["rbm_sigma0"] = B.rbm_sigma0(C.DATASETS[dataset]["n_v"], nh, dataset, S)
    S["fdr_every"] = 10 ** 9; S["eps0"] = NQ.EPS0
    return S


def one_temp_betas(n_v, n_h, beta):
    """(beta_h, beta_v) under which rkm.ProbitRBM's two gains are equal and their product is the matched RBM's: beta sqrt(N_v / N_h), beta sqrt(N_h / N_v)."""
    return beta * math.sqrt(n_v / n_h), beta * math.sqrt(n_h / n_v)


def ordered_energies(vc, hc, U, V, n_v, n_h):
    """From the chains' time means vc (B, N_v) and hc (B, N_h) and the singular vectors U (N_v, P), V (N_h, P) of the current W: the ORDERED ENERGY of
    every singular pair, e_k = <(u_k . vc)(v_k . hc)>_c / sqrt(N_v N_h) (sign-aware, spin units; their sum over all P pairs is e_tot), the planted rows'
    |m_k| and |m_kh| beside it, the exact per-layer frozen fractions q_v = <|vc|^2>_c / N_v and q_h (when U is a complete basis of R^N_v, sum_k (u_k . vc)^2
    = |vc|^2 exactly) and the spin-weighted frozen fraction f_exact = (N_v q_v + N_h q_h) / (N_v + N_h). Returns (e_all, mv_abs, mh_abs, q_v, q_h, f_exact)."""
    pv = vc @ U / math.sqrt(n_v); ph = hc @ V / math.sqrt(n_h)      # (B, P) over all P = min(N_v, N_h) singular pairs, spin units
    e_all = (pv * ph).mean(0)                                        # sign-aware per pair
    mv_abs = np.abs(pv).mean(0); mh_abs = np.abs(ph).mean(0)          # the planted rows' m_k, m_kh
    q_v = float((vc ** 2).sum(1).mean() / n_v); q_h = float((hc ** 2).sum(1).mean() / n_h)
    return e_all, mv_abs, mh_abs, q_v, q_h, (n_v * q_v + n_h * q_h) / (n_v + n_h)


# ---------------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------------
class Run(NQ.Run):
    """The non-equilibrium row (the circuit's or the probit control's recording chain at every chi checkpoint, no FDR) with the per-pair ordered
    energies, the exact frozen fractions, the top-eight susceptibilities and w_eff, and the flip count."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None):
        super().__init__(dataset, arm, nh, seed, device, setting, rates, steps=steps, tag=tag, every=every)
        extra = dict(arm=arm, half=self.half, n_pairs=N_PAIRS, chi_schedule=setting["chi_schedule"])
        if self.spec.get("one_temp"):
            bh, bv = one_temp_betas(self.n_v, nh, setting["beta_paper"])
            self.model.set_betas(bh, bv)
            m = self.model
            extra.update(one_temp=dict(beta_h=bh, beta_v=bv, g_h=m.g_h, g_v=m.g_v, matched_g_h=math.sqrt(setting["beta_paper"] * self.n_v) / m.c_h,
                                       matched_g_v=math.sqrt(setting["beta_paper"] * nh) / m.c_v))
            self.config["probit"].update(g_h=m.g_h, g_v=m.g_v, beta_h=bh, beta_v=bv)
        self.config["mnist_law"] = extra
        jdump(self.config, self.dir / "config.json")

    def chain(self):
        return Q.chain_of(self.model)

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
        # the ordered energies and frozen fractions from the chains' time means
        vc = rec.v_cmean.numpy(); hc = rec.h_cmean.numpy()                      # (B, N_v), (B, N_h)
        e_all, mv_abs, mh_abs, q_v, q_h, f_exact = ordered_energies(vc, hc, U, V, self.n_v, self.nh)
        extra.update(e_tot=float(e_all.sum()), e_top8=float(e_all[:K].sum()), eabs_top8=float((mv_abs[:K] * mh_abs[:K]).sum()), e_abs_all=float(np.abs(e_all).sum()),
                     q_v=q_v, q_h=q_h, f_exact=f_exact,
                     f_top8=(self.n_v * float((mv_abs[:K] ** 2).sum()) + self.nh * float((mh_abs[:K] ** 2).sum())) / (self.n_v + self.nh),
                     n_pairs_all=int(e_all.size), e_rank=int(np.argsort(-np.abs(e_all))[0]) + 1)
        # the per-pair columns: the energy, both magnetizations, chi (paramagnet 1) and its connected form on both layers, w_eff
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
        # amendment 1 (2026-10-28T20:20Z): the per-node linear-response slope factors exp(-(erfinv <s_i>_c)^2) averaged over chains, weighted by each tracked
        # pair's pattern (sum_i u_ki^2 slope_i, sum_j v_kj^2 slope_j), and their plain means: the saturation factor of a NON-UNIFORM mode (the mean direction
        # of a sparse image set freezes the dark pixels fully and the bright ones not at all), which the uniform formula exp(-(erfinv m)^2) misreads
        sl_v = torch.exp(-torch.special.erfinv(rec.v_cmean.clamp(-0.999, 0.999)) ** 2).mean(0).numpy(); sl_h = torch.exp(-torch.special.erfinv(rec.h_cmean.clamp(-0.999, 0.999)) ** 2).mean(0).numpy()
        extra.update(slope_v_mean=float(sl_v.mean()), slope_h_mean=float(sl_h.mean()))
        for j in range(K):
            extra[f"rhov_p{j + 1}"] = float((U[:, j] ** 2) @ sl_v); extra[f"rhoh_p{j + 1}"] = float((V[:, j] ** 2) @ sl_h)
        gh = ch.gain_h(); gv = ch.gain_v()
        extra.update(gain_h_mean=float(gh.mean()), gain_v_mean=float(gv.mean()), gain_h_cv=float(gh.std() / gh.mean()) if gh.numel() > 1 else 0.0,
                     gain_v_cv=float(gv.std() / gv.mean()) if gv.numel() > 1 else 0.0, beta_lin_h=float(ch.beta_lin_h().mean()), beta_lin_v=float(ch.beta_lin_v().mean()))
        if isinstance(ch, Q.CircuitChain):
            extra.update(M_h_mean=float(ch.M_h().mean()), M_v_mean=float(ch.M_v().mean()))
        # amendment 3 (2026-10-28T21:15Z): the same W read by the UNIFORM-gain two-temperature chain (rkm_noneq.ProbitChain with g_h = sqrt(beta N_v) / <M_h>,
        # g_v = sqrt(beta N_h) / <M_v>, the circuit's mean gains with the per-node spread removed), from the same start states and seed: its heat, flips and
        # ordered energy; the circuit's sigma_lin minus this chain's is the normalization-disorder part of the circuit's dissipation (the per-node gain spread
        # grows as W orders: Part S measured the term at the random init only)
        if isinstance(ch, Q.CircuitChain):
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
        extra.update(w_norm=float(m.W.detach().norm()), a_norm=float(m.a.detach().norm()), b_norm=float(m.b.detach().norm()), t_rec=time.time() - t0)
        self._extra = extra
        return out

    def checkpoint(self, step):
        self._extra = {}; self._fdr_pending = False
        row = B.Run.checkpoint(self, step)
        row.update(self._extra)
        return row

    def train(self):
        self._fdr_pending = False
        self.t0 = time.time()
        log(self.dir, f"start {self.id} N {self.N:.1f} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device} arm {self.arm}")
        r = self.checkpoint(0)
        log(self.dir, f"step 0 sv1 {r['sv1']:.4g} weff1 {r['weff_u1']:.3g} chi1 {r.get('chi_p1', float('nan')):.3g} sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} "
                      f"flips {r.get('flips_per_sweep', float('nan')):.1f} t_rec {r.get('t_rec', float('nan')):.2f}s")
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.every == 0 or step == self.steps or self.chi_due(step):
                r = self.checkpoint(step)
                if step % 1000 == 0 or step == self.steps:
                    log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} align {r['align_u1']:.2f} {r['align_u2']:.2f} weff {r['weff_u1']:.3g} {r['weff_u2']:.3g} "
                                  f"sigma {r.get('sig_sigma_per_spin', float('nan')):.4g} lin {r.get('sig_sigma_lin_cv', float('nan')):.4g} flips {r.get('flips_per_sweep', float('nan')):.1f} "
                                  f"e_tot {r.get('e_tot', float('nan')):.3f} e8 {r.get('e_top8', float('nan')):.3f} f {r.get('f_exact', float('nan')):.3f} {time.time() - self.t0:.0f}s")
                    self.save()
        self.save()
        log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")


def make_run(shape, arm, seed, steps=None, tag="", setting=None, every=25):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh)
    return Run(ds, arm, nh, seed, "cpu", S, get_rates(), steps=steps, tag=tag, every=every)


# ---------------------------------------------------------------------------------------------------------------------
# data, bench, declare, run, rows
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    """Build (or load) the two MNIST sets under this root and record their provenance against the collapse scout's data report."""
    import hashlib
    rep = {}; old = jload(COLLAPSE_ROOT / "data" / "data_report.json")
    for name in ("mnist7", "mnist14"):
        D = C.get_data(name); S = D["spins"]
        p = C.data_path(name)
        row = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), cov_eig_top8=D["cov_eig"][:8].tolist(),
                   sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), path=str(p), indices_head=D["indices"][:8].tolist(),
                   collapse_frac_on=old[name]["frac_on"], collapse_cov_eig_top8=old[name]["cov_eig_top8"],
                   same_as_collapse=bool(abs(float((S > 0).mean()) - old[name]["frac_on"]) < 1e-12 and np.allclose(D["cov_eig"][:8], old[name]["cov_eig_top8"])))
        rep[name] = row; print(name, json.dumps(row))
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    out = {}
    for shape in a.shapes:
        for arm in a.arms:
            ds, nh = shape_of(shape)
            S = run_setting(ds, nh, steps=a.steps, chi_schedule=[(a.steps, 10)])
            r = Run(ds, arm, nh, 0, "cpu", S, get_rates(), steps=a.steps, tag="bench", every=10)
            t = time.time(); r.train(); dt = time.time() - t
            rec = [m["t_rec"] for m in r.metrics if "t_rec" in m]; n_chi = len(rec)
            per_ck = float(np.mean(rec)); per_upd = (dt - sum(rec)) / a.steps
            n_full = sum((u - (CHI_SCHEDULE[i - 1][0] if i else 0)) // e for i, (u, e) in enumerate(CHI_SCHEDULE))
            est = (per_upd * STEPS + per_ck * 1.15 * n_full) / 60
            out[f"{shape}_{arm}"] = dict(seconds=dt, steps=a.steps, n_chi=n_chi, per_checkpoint_s=per_ck, per_update_s=per_upd, n_checkpoints_full=int(n_full), est_full_row_min=est)
            print(shape, arm, f"{dt:.1f} s: {per_upd * 1e3:.1f} ms per update, {per_ck:.2f} s per checkpoint, full row about {est:.0f} min")
    p = ROOT / "bench.json"; old = jload(p) if p.exists() else {}; old.update(out); jdump(old, p)


def row_list():
    rows = []
    for shape in SHAPES:
        for arm in ARMS:
            for s in SEEDS[arm]:
                rows.append((shape, arm, s))
    return rows


def cmd_rows(a):
    print("\n".join(f"{s} {arm} {k}" for s, arm, k in row_list()))


def cmd_run(a):
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_declare(a):
    bench = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    co = {s: T.coefficients(C.DATASETS[ds]["n_v"], nh) for s, (ds, nh) in SHAPES.items()}
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-mnist-law",
        base="the collapse scout's declaration results/e4_rkm_collapse/declared.json (the datasets, the circuit, the rate, the budget) and the non-equilibrium, dissipation and dissipation-theory scouts' (results/e4_rkm_noneq, e4_rkm_dissipation, e4_rkm_dissip_theory declared.json) for the chain, the estimators and the law",
        question="does the heat law Q / Q_0 = 1 - k_e sum_k e_k (the dissipation scout's Part V law, derived in Part X) hold on binarized MNIST, where the ordered energy is carried by many singular pairs, and does the dissipation count the learned features there (the dissipation report's own overturning case: 'a non-planted data set where the ordered energy is not carried by a few singular pairs')",
        data="the collapse scout's binarized MNIST 7x7 (N_v 49) and 14x14 (N_v 196): pixels area-pooled, / 255, threshold 0.5 -> +1 else -1, a class-balanced 6000-image subset of the training pool (600 per class, numpy default_rng(4242)), rebuilt under this root by the same code and checked against the scout's data report (data/data_report.json: same_as_collapse)",
        machine=dict(paper="the binarized Kirchhoff machine (rkm.TwinRKM, linear law, beta 0.1, v0 1 V, leak 1e-4 S, init N(0, 1e-3 S), biases 0, the PCD-1 product rule with minibatch 64, the clip 8e-3 S), the collapse scout's machine bit for bit",
                     rbm_1t="the one-temperature control: rkm.ProbitRBM (the circuit's probit conditionals with the conductance normalization frozen at its init mean) with set_betas(beta sqrt(N_v / N_h), beta sqrt(N_h / N_v)): the two gains equal, g_h = g_v = sqrt(beta) / (sigma0 sqrt(2/pi) (N_v N_h)^(1/4)), the product beta_h beta_v = beta^2 so every direction's two-sweep loop gain w_eff equals the matched RBM's and the circuit's at the init; the circuit's rate and clip, the 0.5 rate [<v h>_data - <v h>_free] rule on binarized states (the disorder scout's rbm_t update); float32 as rbm_t"),
        rates="the collapse scout's sized rate 1.275e-5 (results/e4_rkm_collapse/rates.json) on both arms (W in the circuit's units), NOT the 0.1x rate of the later scouts: the brief asks for the collapse scout's rates and budget, under which the first feature (the data mean) orders inside the first 100 updates and the covariance modes between 2000 and 17000 updates on these shapes (results/e4_rkm_collapse/analysis.json departures); the chi cadence is set to resolve both",
        shapes={s: dict(dataset=ds, n_v=C.DATASETS[ds]["n_v"], nh=nh, ratio=nh / C.DATASETS[ds]["n_v"]) for s, (ds, nh) in SHAPES.items()},
        seeds=SEEDS, steps=STEPS, chi_schedule=CHI_SCHEDULE,
        recording="at every chi checkpoint (128 persistent recording chains from data rows, 300 sweeps, burn 75; rkm_noneq.run_chain): sigma per sweep and per spin (the control-variate estimator), its linearized part, its two halves, the heat <Delta E_h>, the flip fractions per layer and the flips per sweep, sigma per flip; the per-chain time means over the 225 recorded sweeps and from them the ordered energy e_k of every singular pair of the current W (sign-aware, spin units), the planted convention eabs_k = m_k m_kh, e_tot over all pairs, e_top8, the exact per-layer frozen fractions q_v, q_h and f_exact = (N_v q_v + N_h q_h) / (N_v + N_h), f_top8; chi_k = var(u_k . v) (paramagnet 1) and the connected chiabs_k on both layers for the top eight pairs; w_eff of the top eight; the SVD, alignments and the collapse scout's columns every 25 updates",
        part1=dict(
            law="the heat, read as the linearized entropy production per spin sigma_lin (Part X: the two-temperature heat flow; sigma_cv and <Delta E_h> fitted beside it), falls as Q / Q_0 = 1 - k_e E with E the ordered energy; the flips per sweep fall as F / F_0 = 1 - k_f f with f the frozen fraction; the per-flip ratio accordingly",
            predictions=dict(
                k_e="k_e in 1.8 to 2.4 on every circuit row when E is the TOTAL ordered energy over all pairs (e_tot; the derivation's alpha (s + 1/s) at the shape's ratio: " + ", ".join(f"{s} {co[s]['k_e_onset']:.2f} at the onset slaving, {co[s]['k_e_saturated']:.2f} saturated" for s in SHAPES) + "); with E = e_top8 the fitted k_e is larger by the share of the ordered energy outside the top eight pairs",
                k_f="k_f in 0.95 to 1.15 with f = f_exact (the exact frozen fraction over all modes); with f_top8 the fitted k_f is larger by the share outside the top eight",
                per_flip="sigma per flip over its init = (1 - k_e E) / (1 - k_f f), falling wherever k_e E > k_f f (predicted on every row: the ratios 4 and 16 of these shapes put f / E at 0.85 and 0.59 at the onset slaving)",
                residual="the rms residual of the fitted law against the row's own series under 0.04 of Q_0 on sigma_lin (the planted rows' residuals 0.01 to 0.03) when E is e_tot; the law with e_top8 or f_top8 carries a residual that grows with the number of pairs that order"),
            alternative="the law holds per mode but the sum over many weak modes smears the kinks: the fit on e_tot keeps k_e in band with a small residual while Part 2's detector resolves fewer breaks than the number of modes that order",
            fit="k_e and k_f by least squares (e4_rkm_dissip_theory.fit_k) over the whole row and, beside it, over the first 3000 updates (the modes that order early) on sigma_lin / sigma_lin(0), sigma_cv / sigma_cv(0), dE_h / dE_h(0), flips / flips(0) against e_tot, e_top8, eabs_top8, f_exact, f_top8; per row, then the mean, sd and range over seeds per shape"),
        part2=dict(
            detector="binary segmentation of the heat sigma_lin against the training coordinate: the series on the chi checkpoints with the step as the coordinate, a two-segment continuous fit (rkm_noneq.two_segment_fit) on the current segment, the split accepted when |z| of the slope change exceeds 3 and both pieces keep at least 6 checkpoints, recursed to depth 4 (at most 15 breaks); run on the whole row with the coordinate log10(step + 10) (the mean mode orders in the first 100 updates and the covariance modes at thousands) and, per mode, against w_eff along u_k in the window from the previous mode's saturation (the theory reader's rule: e_(k-1) smoothed within 5 percent of its plateau) to 1.5x the distance past mode k's chi peak",
            onsets="a feature's onset is read three ways: (i) the departure step of e_k (the first chi checkpoint at which the smoothed e_k exceeds 0.02 and stays above it for 3 checkpoints), (ii) the chi peak of the mode (the first local maximum of the 3-point-smoothed chi_k above 3x its base, rkm_noneq.first_local_peak's rule), (iii) the mean-field onset w_k = (rho_v rho_h)^(-1/2) with rho_L = exp(-sum_(j<k) (erfinv m_jL)^2) sqrt((1 + V0) / (1 + V0 (1 - sum_(j<k) m_jO^2))) under the earlier modes' frozen fractions at the window's start (second_onset_pred generalized), a mode counted as ordered when its e_k ends above 0.02",
            matching="a detected break matches a feature when it lies within 0.5 of the gap to the neighbouring onsets (in the same coordinate) of that feature's onset (i); the count reported is the number of DISTINCT features matched by at least one break, against the number of modes that order",
            predictions=dict(resolved="on 7x7 the detector resolves the first two or three features (the mean mode and the first one or two covariance modes) before the breaks merge; on 14x14 three or four (the covariance eigenvalues are better separated: gaps over bulk 0.46 / 0.12 / 0.13 / 0.09 against 0.48 / 0.23 / 0.15 / 0.07 at 7x7, data_report.json, but the circuit's onsets there are more spread in training time, results/e4_rkm_collapse/analysis.json)",
                             gap="two onsets merge when they lie closer than 0.12 in w_eff (the landed first and second breaks sit 0.01 to 0.12 from their predicted onsets, results/e4_rkm_dissip_theory/reader.json kink_minus_onset_pred over the eight off-diagonal shapes; the first break's band above its onset 0.04 to 0.11): in the step coordinate, closer than the width of the earlier mode's rise (its e_k from 0.02 to 0.95 of its plateau)",
                             order="the breaks come in the order of the data modes (the mean, then the covariance modes in the order of their eigenvalues) and each matched break's after-slope is more negative than its before-slope (the heat falls faster once a new mode orders), as on the planted rows",
                             shifted_onset="where a per-mode window exists, the break against w_eff along u_k sits within 0.15 of the shifted mean-field onset (iii), above w_k = 1 by the earlier modes' frozen fractions")),
        part3=dict(control="rbm_1t at seed 0 on every shape, the same data, rate and budget; its LINEARIZED entropy production is zero to roundoff at every checkpoint (equal gains: the two-temperature heat flow vanishes identically; the bench row read 1e-20 against the circuit's 1.4e-2 per spin), and its total sigma per spin is the probit comparator's residual alone: at the init 4e-5 per spin per sweep on (196, 784) (the 200-update bench row mnist14_rbm_1t_nh784_s0_bench, 2.5 decades under the circuit's 1.4e-2), and it does NOT fall with the ordering as the circuit's heat does: Part V's diagonal finding (the comparator residual rises with the ordering) is predicted here too, the control's sigma at the end above its init (the bench row read 3.1e-4 at e_tot 0.39) while staying at least a decade under the circuit's sigma at the same checkpoint; its flips per sweep fall as 1 - k_f f_exact with k_f in 0.95 to 1.15 (the frozen-fraction law is the ordering's, not the temperature split's); its features order at the same w_eff as the circuit's (the loop gains are equal at the init) and in the same order",
                   pilot="this clause was written after the two 200-update bench rows (bench.json), which are not rows of the plan; the circuit's bench row read the heat at 0.264 of its init at e_tot 0.503 after the mean mode's ordering (k 1.46 on that one mode over 200 updates), which is NOT used to set Part 1's band (the derivation's 1.8 to 2.4 stands as declared; a k_e under it on the mean mode is a finding about the non-uniform mean direction, the theory's 'a layer saturates node by node' bend)",
                   reading="so the real-data statement separates the two-temperature HEAT (the circuit's sigma_lin, falling by the law) from the rule's own FLIP statistics (shared by both machines) and from the comparator's own residual (the control's sigma, rising)"),
        extension="if both lanes finish the 16 declared rows inside 5 hours, the control runs seeds 1 and 2 on every shape (4 more rows per seed) and is read on three seeds; declared here so that the addition is not an amendment",
        budget=dict(lanes="two single-thread lanes on logical cores 15 and 16 (taskset), CUDA hidden, nothing on the GPU", hours=8,
                    rows=f"{len(row_list())} rows: paper x 3 seeds x 4 shapes, rbm_1t x 1 seed x 4 shapes", cut_order=CUT_ORDER, bench=bench),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended", len(d["amendments"]))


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
    """The chi-checkpoint series of a row: the heat forms, the flips, the ordered energies, the frozen fractions, the per-pair columns."""
    M, cfg = C.load_run(d)
    fin = np.isfinite(M["sig_sigma_cv"])
    n = cfg["n_v"] + cfg["nh"]
    S = dict(step=M["step"][fin], sigma=M["sig_sigma_per_spin"][fin], sigma_se=M["sig_sigma_per_spin_se"][fin], lin=M["sig_sigma_lin_cv"][fin] / n,
             nl=M["sig_sigma_nl_cv"][fin] / n, dEh=M["sig_dE_h"][fin], flips=M["flips_per_sweep"][fin], per_flip=M["sig_per_flip"][fin], lin_per_flip=M["sig_lin_per_flip"][fin],
             e_tot=M["e_tot"][fin], e_top8=M["e_top8"][fin], eabs_top8=M["eabs_top8"][fin], e_abs_all=M["e_abs_all"][fin], q_v=M["q_v"][fin], q_h=M["q_h"][fin],
             f_exact=M["f_exact"][fin], f_top8=M["f_top8"][fin], t_rec=M["t_rec"][fin])
    K = N_PAIRS
    for key in ("e_p", "eabs_p", "mv_p", "mh_p", "chi_p", "chiabs_p", "chih_p", "chiabsh_p", "weff_p"):
        S[key.rstrip("_p")] = np.stack([M[f"{key}{j + 1}"][fin] for j in range(K)], 1)
    for key in ("rhov_p", "rhoh_p"):
        if f"{key}1" in M:
            S[key.rstrip("_p")] = np.stack([M[f"{key}{j + 1}"][fin] for j in range(K)], 1)
    if "slope_v_mean" in M:
        S["slope_v_mean"] = M["slope_v_mean"][fin]; S["slope_h_mean"] = M["slope_h_mean"][fin]
    for key in ("gain_h_cv", "gain_v_cv", "beta_lin_h", "beta_lin_v", "sig_sigma_nl_cv", "sig_sigma_h", "sig_sigma_v"):
        if key in M:
            S[key] = M[key][fin]
    if "unif_sigma_per_spin" in M and np.isfinite(M["unif_sigma_per_spin"][fin]).all():
        S["unif_sigma"] = M["unif_sigma_per_spin"][fin]; S["unif_lin"] = M["unif_lin_cv"][fin] / n; S["unif_nl"] = M["unif_nl_cv"][fin] / n; S["unif_flips"] = M["unif_flips"][fin]
        S["unif_e_tot"] = M["unif_e_tot"][fin]; S["unif_f_exact"] = M["unif_f_exact"][fin]; S["unif_q_v"] = M["unif_q_v"][fin]; S["unif_q_h"] = M["unif_q_h"][fin]
        S["disorder_lin"] = S["lin"] - S["unif_lin"]
    S["align"] = np.stack([M[f"align_u{j + 1}"][fin] for j in range(min(6, K))], 1)
    S["best_mode"] = np.stack([M[f"best_mode_u{j + 1}"][fin] for j in range(min(6, K))], 1)
    S["mode_weff"] = np.stack([M[f"mode{b}_weff"][fin] for b in range(K_MODES + 1)], 1)
    S["mode_align"] = np.stack([M[f"mode{b}_align"][fin] for b in range(K_MODES + 1)], 1)
    S["mode_sv_index"] = np.stack([M[f"mode{b}_sv_index"][fin] for b in range(K_MODES + 1)], 1)
    return S, M, cfg


def smooth3(y):
    y = np.asarray(y, dtype=float); k = np.convolve(y, np.ones(3) / 3.0, mode="same"); k[0] = y[0]; k[-1] = y[-1]; return k


E_ON = 0.02        # a mode's ordered energy above this (held 3 checkpoints) marks its departure; a mode ends ordered when its last e_k exceeds it
Z_BREAK = 3.0
MIN_SEG = 6
MAX_DEPTH = 4


def formula_check(S, n_v, n_h):
    """The derivation's full form and its first-order form evaluated on the row's own top-eight magnetization series (uniform saturation factors, V0 bare),
    against the measured sigma_lin / init: rms, endpoint; and the same with the single pair 1 (the mean mode) only."""
    y = S["lin"] / S["lin"][0]; out = {}
    for name, K in (("top8", N_PAIRS), ("pair1", 1)):
        mv = S["mv"][:, :K]; mh = S["mh"][:, :K]
        full = T.heat_formula(mv, mh, n_v, n_h); lin1 = T.heat_linear(mv, mh, n_v, n_h)
        ok = np.isfinite(full)
        out[name] = dict(full_rms=float(np.sqrt(np.nanmean((full[ok] - y[ok]) ** 2))) if ok.any() else None, full_end=float(full[-1]), linear_rms=float(np.sqrt(np.nanmean((lin1 - y) ** 2))), linear_end=float(lin1[-1]),
                         meas_end=float(y[-1]), full_min=float(np.nanmin(full)) if ok.any() else None)
    # amendment 1: the per-node form of the same derivation, Phi_L / P_L = (1 - q_O) sqrt((1 + V0) / (1 + V0 (1 - q_O))) <slope_i>_L with the exact frozen
    # fraction of the sourcing layer and the plain mean of the per-node slope factors (recorded from amendment 1 on), Q / Q_0 = (r Phi_v - Phi_h) / (r - 1)
    if "slope_v_mean" in S:
        V0 = T.V0_BARE; r = T.r_eff(n_v, n_h)
        phv = (1 - S["q_h"]) * np.sqrt((1 + V0) / (1 + V0 * (1 - S["q_h"]))) * S["slope_v_mean"]
        phh = (1 - S["q_v"]) * np.sqrt((1 + V0) / (1 + V0 * (1 - S["q_v"]))) * S["slope_h_mean"]
        if abs(r - 1) > 1e-9:
            node = (r * phv - phh) / (r - 1)
            out["node"] = dict(rms=float(np.sqrt(np.mean((node - y) ** 2))), end=float(node[-1]), meas_end=float(y[-1]), r=r, phv_end=float(phv[-1]), phh_end=float(phh[-1]),
                               slope_v_end=float(S["slope_v_mean"][-1]), slope_h_end=float(S["slope_h_mean"][-1]), corr=float(np.corrcoef(node, y)[0, 1]))
        else:
            out["node"] = dict(rms=None, note="diagonal: r = 1, Q_0 = 0", phv_end=float(phv[-1]), phh_end=float(phh[-1]))
    return out


def law_fits(S, first_steps=3000):
    """Part 1: k and the rms residual of y / y(0) = 1 - k x for the heat forms against the energy and frozen-fraction variables, whole row and early."""
    ys = dict(lin=S["lin"], sigma=S["sigma"], dEh=S["dEh"], flips=S["flips"], per_flip=S["per_flip"], lin_per_flip=S["lin_per_flip"])
    xs = dict(e_tot=S["e_tot"], e_top8=S["e_top8"], eabs_top8=S["eabs_top8"], e_abs_all=S["e_abs_all"], f_exact=S["f_exact"], f_top8=S["f_top8"])
    out = {}
    early = S["step"] <= first_steps
    for yn, y in ys.items():
        if y[0] == 0 or not np.isfinite(y[0]):
            continue
        yy = y / y[0]
        out[yn] = {}
        for xn, x in xs.items():
            f = T.fit_k(x, yy); fe = T.fit_k(x[early], yy[early])
            out[yn][xn] = dict(k=f["k"], intercept=f["intercept"], rms=f["rms"], n=f["n"], k_early=fe["k"], rms_early=fe["rms"], x_max=float(np.nanmax(x)),
                               corr=float(np.corrcoef(x, yy)[0, 1]) if np.std(x) > 0 else None)
        out[yn]["end_over_init"] = float(yy[-1]); out[yn]["min_over_init"] = float(np.nanmin(yy))
    # the derivation's full form (e4_rkm_dissip_theory.heat_formula: the per-layer fluctuation heats with the uniform saturation factors, V0 bare) and its
    # first-order form on the top-eight (m_v, m_h) series, against the measured sigma_lin / init: the rms and the endpoint
    # the per-flip ratio law: (1 - k_e e_tot) / (1 - k_f f_exact) with the fitted k's against the measured per flip
    ke = out["lin"]["e_tot"]["k"]; kf = out["flips"]["f_exact"]["k"]
    if ke is not None and kf is not None:
        pred = (1 - ke * S["e_tot"]) / np.maximum(1 - kf * S["f_exact"], 1e-6); meas = S["lin_per_flip"] / S["lin_per_flip"][0]
        out["per_flip_ratio_law"] = dict(k_e=ke, k_f=kf, rms=float(np.sqrt(np.nanmean((pred - meas) ** 2))), end_pred=float(pred[-1]), end_meas=float(meas[-1]))
    return out


def mode_onsets(S, n_v, n_h):
    """Part 2 (i) to (iii) per tracked pair: the departure step of e_k, its chi peak (searched from the previous pair's saturation to this pair's own
    saturation: amendment 1, the rank-k direction is a bulk direction before the pair orders and its early chi is noise), its plateau and saturation, the
    ordered flag, and the mean-field onset shifted by the earlier modes' frozen fractions in two forms: the uniform one (the theory reader's, declared) and
    the node-weighted one (amendment 1: the pair-weighted per-node slope factors rhov_p, rhoh_p recorded on the row, times the bulk-variance factors from the
    exact frozen fractions of the other layer), both read at the pair's departure checkpoint."""
    st = S["step"]; E = S["e"]; out = []
    V0 = T.V0_BARE
    prev_sat = 0
    for j in range(E.shape[1]):
        ek = smooth3(np.abs(E[:, j]))
        above = ek > E_ON; dep = None
        for i in range(len(above) - 2):
            if above[i] and above[i:i + 3].all():
                dep = i; break
        plateau = float(np.nanmax(ek)); ordered = bool(ek[-1] > E_ON)
        rec = dict(pair=j + 1, departed=dep is not None, dep_step=int(st[dep]) if dep is not None else None, dep_index=dep, e_end=float(E[-1, j]), e_plateau=plateau, ordered=ordered,
                   weff_at_dep=float(S["weff"][dep, j]) if dep is not None else None, window_start_index=int(prev_sat))
        if dep is not None:
            cand = np.where(ek >= 0.95 * plateau)[0]; sat = int(cand[0]) if cand.size else None
            rec["sat_index"] = sat; rec["sat_step"] = int(st[sat]) if sat is not None else None
            lo = np.where(ek >= 0.1 * plateau)[0]; hi = np.where(ek >= 0.9 * plateau)[0]
            rec["t10"] = int(st[lo[0]]) if lo.size else None; rec["t90"] = int(st[hi[0]]) if hi.size else None
            rec["rise_width_steps"] = (rec["t90"] - rec["t10"]) if (lo.size and hi.size) else None
            # the chi peak inside [prev_sat, sat]: the first local maximum of the smoothed chi above 3x the base (the median of the first five values of the
            # row), followed by a fall of 10 percent before any higher value; else the argmax in the window
            chi = S["chi"][:, j]; base_ = float(np.nanmedian(chi[:5])); k3 = smooth3(chi)
            a0 = int(prev_sat); a1 = int(sat) if sat is not None else int(st.size - 1); a1 = max(a1, a0 + 2)
            pk = None
            for i in range(max(a0, 1), min(a1, k3.size - 1)):
                if k3[i] >= k3[i - 1] and k3[i] > k3[i + 1] and k3[i] > 3 * base_:
                    later = k3[i + 1:a1 + 1]; higher = np.where(later > k3[i])[0]; seg = later[: higher[0]] if higher.size else later
                    if seg.size and seg.min() <= 0.9 * k3[i]:
                        pk = i; break
            if pk is None:
                pk = a0 + int(np.nanargmax(chi[a0:a1 + 1]))
            rec.update(chi_peak_index=int(pk), chi_peak_step=int(st[pk]), chi_peak=float(chi[pk]), chi_peak_weff=float(S["weff"][pk, j]), chi_base=base_, chi_peak_window=[int(st[a0]), int(st[a1])])
            # the uniform shifted onset (declared) at the departure checkpoint
            mv_prev = S["mv"][dep, :j]; mh_prev = S["mh"][dep, :j]
            fv = float(np.clip((mv_prev ** 2).sum(), 0, 0.999)); fh = float(np.clip((mh_prev ** 2).sum(), 0, 0.999))
            rho_v = math.exp(-float((erfinv(np.clip(mv_prev, 0, 0.999)) ** 2).sum())) * math.sqrt((1 + V0) / (1 + V0 * (1 - fh)))
            rho_h = math.exp(-float((erfinv(np.clip(mh_prev, 0, 0.999)) ** 2).sum())) * math.sqrt((1 + V0) / (1 + V0 * (1 - fv)))
            rec.update(onset_pred_weff=1.0 / math.sqrt(rho_v * rho_h), rho_v=rho_v, rho_h=rho_h, frozen_v_prev=fv, frozen_h_prev=fh)
            # the node-weighted shifted onset (amendment 1): the pair-weighted slope factors times the variance factors from the exact frozen fractions
            if "rhov" in S:
                qv = float(np.clip(S["q_v"][dep], 0, 0.999)); qh = float(np.clip(S["q_h"][dep], 0, 0.999))
                rv = float(S["rhov"][dep, j]) * math.sqrt((1 + V0) / (1 + V0 * (1 - qh))); rh = float(S["rhoh"][dep, j]) * math.sqrt((1 + V0) / (1 + V0 * (1 - qv)))
                rec.update(onset_pred_node=1.0 / math.sqrt(max(rv * rh, 1e-12)), rhov_node=float(S["rhov"][dep, j]), rhoh_node=float(S["rhoh"][dep, j]), q_v_at_dep=qv, q_h_at_dep=qh)
                # the same at the window's start (before the pair's own ordering touches the slopes)
                i0 = int(prev_sat)
                qv0 = float(np.clip(S["q_v"][i0], 0, 0.999)); qh0 = float(np.clip(S["q_h"][i0], 0, 0.999))
                rv0 = float(S["rhov"][i0, j]) * math.sqrt((1 + V0) / (1 + V0 * (1 - qh0))); rh0 = float(S["rhoh"][i0, j]) * math.sqrt((1 + V0) / (1 + V0 * (1 - qv0)))
                rec["onset_pred_node_at_window_start"] = 1.0 / math.sqrt(max(rv0 * rh0, 1e-12))
            if sat is not None:
                prev_sat = max(prev_sat, sat)
        out.append(rec)
    return out


def segment_breaks(x, y, z_min=Z_BREAK, min_seg=MIN_SEG, max_depth=MAX_DEPTH):
    """Binary segmentation: the best two-segment fit of y against x on [lo, hi); accept the break when |z| > z_min and both pieces keep min_seg points; recurse."""
    breaks = []

    def rec(lo, hi, depth):
        if hi - lo < 2 * min_seg + 1 or depth > max_depth:
            return
        f = NQ.two_segment_fit(x[lo:hi], y[lo:hi], min_pts=min_seg)
        if not f or not np.isfinite(f["z_change"]) or abs(f["z_change"]) < z_min:
            return
        i = lo + int(np.searchsorted(x[lo:hi], f["breakpoint"]))
        breaks.append(dict(index=int(i), x=float(f["breakpoint"]), z=float(f["z_change"]), slope_before=f["slope_before"], slope_after=f["slope_after"], depth=depth, n=int(hi - lo)))
        rec(lo, i, depth + 1); rec(i, hi, depth + 1)
    rec(0, len(x), 0)
    return sorted(breaks, key=lambda b: b["index"])


REL_STEEP = 0.3        # amendment 1: an accepted onset steepens the fall by at least 30 percent of the slope before it AND by at least 0.02 of Q_0 per decade
ABS_STEEP = 0.02
MERGE_DEC = 0.3        # breaks closer than this (decades of training updates) are one onset; the earliest is kept


def accept_onsets(br):
    """Amendment 1's acceptance on the declared breaks: the fall rate increases (slope_after < min(slope_before, 0)), the steepening is at least REL_STEEP of
    |slope_before| and at least ABS_STEEP per decade, and breaks within MERGE_DEC decades are one onset (the earliest kept). Returns the accepted onsets in order."""
    cand = [b for b in br if b["slope_after"] < min(b["slope_before"], 0.0) and abs(b["slope_after"] - b["slope_before"]) >= REL_STEEP * abs(b["slope_before"]) and abs(b["slope_after"] - b["slope_before"]) >= ABS_STEEP]
    cand = sorted(cand, key=lambda b: b["x"])
    out = []
    for b in cand:
        if out and b["x"] - out[-1]["x"] < MERGE_DEC:
            out[-1]["merged"] = out[-1].get("merged", 0) + 1; continue
        out.append(dict(b, merged=0))
    return out


def match_breaks(br, dep, xs_on):
    """Match each break to the nearest departed pair in the coordinate: the declared tolerance (half the gap to the neighbouring onsets, at least 0.1 decade) and the
    strict one (the pair's own rise width in the coordinate, at least 0.1 decade). Returns (matched, matched_strict) dicts pair -> breaks."""
    matched = {}; matched_strict = {}
    for b in br:
        if not dep:
            break
        dist = np.abs(xs_on - b["x"]); j = int(np.argmin(dist))
        gaps = []
        if j > 0:
            gaps.append(xs_on[j] - xs_on[j - 1])
        if j < len(dep) - 1:
            gaps.append(xs_on[j + 1] - xs_on[j])
        tol = max(0.5 * min(gaps), 0.1) if gaps else 0.3
        b["nearest_pair"] = dep[j]["pair"]; b["dist_decades"] = float(dist[j]); b["tol"] = float(tol); b["matched"] = bool(dist[j] <= tol)
        t10, t90 = dep[j].get("t10"), dep[j].get("t90")
        wid = (np.log10(t90 + 10.0) - np.log10(t10 + 10.0)) if (t10 is not None and t90 is not None) else 0.0
        b["tol_strict"] = float(max(wid, 0.1)); b["matched_strict"] = bool(dist[j] <= b["tol_strict"])
        b["after_more_negative"] = bool(b["slope_after"] < b["slope_before"])
        if b["matched"]:
            matched.setdefault(dep[j]["pair"], []).append(b)
        if b["matched_strict"]:
            matched_strict.setdefault(dep[j]["pair"], []).append(b)
    return matched, matched_strict


def detect_features(S, onsets, n_v, n_h):
    """Part 2: the declared breaks of the heat against log10(step + 10) over the whole row (binary segmentation at |z| > 3), amendment 1's accepted onsets among
    them, both matched to the departed pairs' onsets; the per-mode window fits against w_eff along u_k."""
    st = S["step"]; x = np.log10(st + 10.0); y = S["lin"] / S["lin"][0]
    br = segment_breaks(x, y)
    for b in br:
        b["step"] = float(st[b["index"]])
    dep = [o for o in onsets if o["departed"]]
    xs_on = np.log10(np.array([o["dep_step"] for o in dep], dtype=float) + 10.0)
    matched, matched_strict = match_breaks(br, dep, xs_on)
    acc = accept_onsets(br)
    acc_m, acc_ms = match_breaks(acc, dep, xs_on)
    n_ordered = int(sum(1 for o in onsets if o["ordered"]))
    out = dict(n_breaks=len(br), breaks=br, n_departed=len(dep), n_ordered=n_ordered, matched_pairs=sorted(matched), n_matched=len(matched),
               matched_pairs_strict=sorted(matched_strict), n_matched_strict=len(matched_strict),
               n_breaks_matched=int(sum(1 for b in br if b.get("matched"))), n_after_more_negative=int(sum(1 for b in br if b.get("after_more_negative"))),
               order_ok=bool(sorted(matched) == list(range(1, len(matched) + 1))) if matched else None,
               accepted=acc, n_accepted=len(acc), accepted_pairs=sorted(acc_m), n_accepted_matched=len(acc_m), accepted_pairs_strict=sorted(acc_ms), n_accepted_matched_strict=len(acc_ms),
               n_accepted_unmatched=int(sum(1 for b in acc if not b.get("matched"))), n_accepted_unmatched_strict=int(sum(1 for b in acc if not b.get("matched_strict"))),
               accepted_order_ok=bool(sorted(acc_m) == list(range(1, len(acc_m) + 1))) if acc_m else None)
    # per-mode windows against w_eff along u_k: from the previous pair's saturation to 1.5x past this pair's chi peak
    win = []
    for j, o in enumerate(onsets):
        if not o["departed"] or o.get("chi_peak_index") is None:
            continue
        i0 = min(int(o.get("window_start_index", 0)), o["chi_peak_index"])
        ipk = o["chi_peak_index"]; i1 = min(len(st) - 1, ipk + max((ipk - i0) // 2, 5))
        if i1 - i0 < 2 * MIN_SEG:
            win.append(dict(pair=o["pair"], status="window too short", n=int(i1 - i0))); continue
        w = S["weff"][i0:i1 + 1, j]; yy = y[i0:i1 + 1]
        if not np.all(np.isfinite(w)) or np.nanmax(w) - np.nanmin(w) < 1e-6:
            win.append(dict(pair=o["pair"], status="flat w_eff")); continue
        f = NQ.two_segment_fit(w, yy, min_pts=MIN_SEG)
        rec = dict(pair=o["pair"], status="ok" if f else "no fit", i0=int(i0), i1=int(i1), n=int(i1 - i0 + 1), steps=[int(st[i0]), int(st[i1])], w_range=[float(np.nanmin(w)), float(np.nanmax(w))],
                   onset_pred=o.get("onset_pred_weff"), onset_pred_node=o.get("onset_pred_node"), onset_pred_node_at_window_start=o.get("onset_pred_node_at_window_start"), chi_peak_weff=o.get("chi_peak_weff"))
        if f:
            rec.update(kink_w=f["breakpoint"], z=f["z_change"], slope_before=f["slope_before"], slope_after=f["slope_after"], kink_minus_onset_pred=f["breakpoint"] - o["onset_pred_weff"],
                       kink_minus_one=f["breakpoint"] - 1.0, kink_minus_chi_peak=f["breakpoint"] - o["chi_peak_weff"], after_more_negative=bool(f["slope_after"] < f["slope_before"]),
                       significant=bool(abs(f["z_change"]) > Z_BREAK), within_band=bool(abs(f["breakpoint"] - o["onset_pred_weff"]) <= 0.15))
            if o.get("onset_pred_node") is not None:
                rec.update(kink_minus_onset_node=f["breakpoint"] - o["onset_pred_node"], within_band_node=bool(abs(f["breakpoint"] - o["onset_pred_node"]) <= 0.15),
                           kink_minus_onset_node_ws=f["breakpoint"] - o["onset_pred_node_at_window_start"])
        win.append(rec)
    out["windows"] = win
    return out


def row_analysis(d):
    S, M, cfg = series_of(d)
    n_v, n_h = cfg["n_v"], cfg["nh"]
    on = mode_onsets(S, n_v, n_h)
    out = dict(id=d.name, shape=shape_name(cfg["dataset"], n_h), arm=cfg["arm"], seed=cfg["seed"], n_v=n_v, nh=n_h, ratio=n_h / n_v, steps=int(S["step"][-1]), n_chi=int(S["step"].size),
               seconds=float(M["t"][-1]), t_rec_mean=float(np.nanmean(S["t_rec"])), law=law_fits(S), formula=formula_check(S, n_v, n_h), onsets=on, features=detect_features(S, on, n_v, n_h),
               init=dict(sigma=float(S["sigma"][0]), lin=float(S["lin"][0]), nl=float(S["nl"][0]), flips=float(S["flips"][0]), per_flip=float(S["per_flip"][0]), e_tot=float(S["e_tot"][0]), f_exact=float(S["f_exact"][0])),
               gain_cv=dict(h_init=float(S["gain_h_cv"][0]), v_init=float(S["gain_v_cv"][0]), h_end=float(S["gain_h_cv"][-1]), v_end=float(S["gain_v_cv"][-1]),
                            beta_lin_h_over_v_init=float(S["beta_lin_h"][0] / S["beta_lin_v"][0]), beta_lin_h_over_v_end=float(S["beta_lin_h"][-1] / S["beta_lin_v"][-1])),
               end=dict(sigma=float(S["sigma"][-1]), lin=float(S["lin"][-1]), nl=float(S["nl"][-1]), flips=float(S["flips"][-1]), per_flip=float(S["per_flip"][-1]), e_tot=float(S["e_tot"][-1]), e_top8=float(S["e_top8"][-1]),
                        f_exact=float(S["f_exact"][-1]), f_top8=float(S["f_top8"][-1]), q_v=float(S["q_v"][-1]), q_h=float(S["q_h"][-1]), share_top8=float(S["e_top8"][-1] / S["e_tot"][-1]) if S["e_tot"][-1] else None),
               sigma_change=float(S["sigma"][-1] - S["sigma"][0]), sigma_max=float(np.nanmax(S["sigma"])), sigma_se_mean=float(np.nanmean(S["sigma_se"])), lin_absmax=float(np.nanmax(np.abs(S["lin"]))),
               order_of_departure=[o["pair"] for o in sorted([o for o in on if o["departed"]], key=lambda o: o["dep_step"])],
               data_mode_of_pair={o["pair"]: int(S["best_mode"][-1, o["pair"] - 1]) for o in on if o["pair"] <= 6})
    if "unif_lin" in S and abs(S["unif_lin"][0]) > 1e-6 * abs(S["lin"][0]) and abs(S["lin"][0]) > 0:
        y = S["unif_lin"] / S["unif_lin"][0]; yl = S["lin"] / S["lin"][0]
        fe = T.fit_k(S["unif_e_tot"], y); ff = T.fit_k(S["unif_f_exact"], S["unif_flips"] / S["unif_flips"][0])
        dis = S["disorder_lin"]
        out["uniform"] = dict(k_e_e_tot=fe["k"], rms_e=fe["rms"], k_f_f_exact=ff["k"], rms_f=ff["rms"], lin_init=float(S["unif_lin"][0]), lin_end=float(S["unif_lin"][-1]), end_over_init=float(y[-1]), min_over_init=float(np.nanmin(y)),
                              e_tot_end=float(S["unif_e_tot"][-1]), f_exact_end=float(S["unif_f_exact"][-1]), circuit_lin_init=float(S["lin"][0]), circuit_lin_end=float(S["lin"][-1]),
                              disorder_init=float(dis[0]), disorder_end=float(dis[-1]), disorder_max=float(np.nanmax(dis)), disorder_end_over_circuit_init=float(dis[-1] / S["lin"][0]),
                              disorder_share_end=float(dis[-1] / S["lin"][-1]) if S["lin"][-1] else None, uniform_share_of_init=float(S["unif_lin"][0] / S["lin"][0]),
                              circuit_minus_uniform_rms_over_init=float(np.sqrt(np.mean((yl - y) ** 2))), uniform_monotone=bool(np.all(np.diff(smooth3(y)) <= 0.01)),
                              corr_disorder_vs_gain_cv=float(np.corrcoef(dis, S["gain_h_cv"] ** 2 + S["gain_v_cv"] ** 2)[0, 1]) if "gain_h_cv" in S else None)
    elif "unif_lin" in S:
        dis = S["disorder_lin"]
        out["uniform"] = dict(note="diagonal: the uniform-gain chain is one temperature, its linearized entropy production is zero", lin_init=float(S["unif_lin"][0]), lin_end=float(S["unif_lin"][-1]),
                              circuit_lin_init=float(S["lin"][0]), circuit_lin_end=float(S["lin"][-1]), disorder_init=float(dis[0]), disorder_end=float(dis[-1]), disorder_share_end=1.0, uniform_share_of_init=0.0,
                              disorder_end_over_circuit_init=float(dis[-1] / S["lin"][0]) if S["lin"][0] else None, uniform_monotone=None, k_e_e_tot=None, rms_e=None, k_f_f_exact=T.fit_k(S["unif_f_exact"], S["unif_flips"] / S["unif_flips"][0])["k"],
                              rms_f=None, end_over_init=None, min_over_init=None, circuit_minus_uniform_rms_over_init=None, corr_disorder_vs_gain_cv=float(np.corrcoef(dis, S["gain_h_cv"] ** 2 + S["gain_v_cv"] ** 2)[0, 1]) if "gain_h_cv" in S else None,
                              e_tot_end=float(S["unif_e_tot"][-1]), f_exact_end=float(S["unif_f_exact"][-1]))
    out["_series"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in S.items() if k in ("step", "sigma", "sigma_se", "lin", "nl", "dEh", "flips", "per_flip", "lin_per_flip", "e_tot", "e_top8", "eabs_top8", "f_exact", "f_top8", "q_v", "q_h", "e", "chi", "weff", "mv", "mh", "unif_lin", "unif_sigma", "unif_flips", "unif_e_tot", "unif_f_exact", "disorder_lin", "gain_h_cv", "gain_v_cv")}
    return out


def gstats(vals):
    return T.gstats(vals)


def cmd_analyze(a):
    rows = {}
    for d in finished_rows():
        try:
            rows[d.name] = row_analysis(d)
        except Exception as ex:   # noqa: BLE001
            print("skip", d.name, repr(ex))
    groups = {}
    for r in rows.values():
        groups.setdefault(f"{r['shape']}_{r['arm']}", []).append(r)
    summ = {}
    for key, rs in groups.items():
        g = dict(shape=rs[0]["shape"], arm=rs[0]["arm"], n=len(rs), seeds=[r["seed"] for r in rs], n_v=rs[0]["n_v"], nh=rs[0]["nh"], ratio=rs[0]["ratio"],
                 coefficients=T.coefficients(rs[0]["n_v"], rs[0]["nh"]))
        for yn in ("lin", "sigma", "dEh", "flips", "per_flip", "lin_per_flip"):
            for xn in ("e_tot", "e_top8", "eabs_top8", "f_exact", "f_top8"):
                vals = [r["law"].get(yn, {}).get(xn) for r in rs]
                vals = [v for v in vals if v]
                if vals:
                    g[f"k_{yn}_{xn}"] = gstats([v["k"] for v in vals]); g[f"rms_{yn}_{xn}"] = gstats([v["rms"] for v in vals]); g[f"kearly_{yn}_{xn}"] = gstats([v["k_early"] for v in vals])
            g[f"end_{yn}"] = gstats([r["law"].get(yn, {}).get("end_over_init") for r in rs])
        g["per_flip_ratio_rms"] = gstats([r["law"].get("per_flip_ratio_law", {}).get("rms") for r in rs])
        g["sigma_init"] = gstats([r["init"]["sigma"] for r in rs]); g["sigma_end"] = gstats([r["end"]["sigma"] for r in rs]); g["sigma_change"] = gstats([r["sigma_change"] for r in rs])
        g["sigma_max"] = gstats([r["sigma_max"] for r in rs]); g["sigma_se_mean"] = gstats([r["sigma_se_mean"] for r in rs]); g["lin_absmax"] = gstats([r["lin_absmax"] for r in rs])
        g["e_tot_end"] = gstats([r["end"]["e_tot"] for r in rs]); g["e_top8_end"] = gstats([r["end"]["e_top8"] for r in rs]); g["share_top8_end"] = gstats([r["end"]["share_top8"] for r in rs])
        g["lin_init"] = gstats([r["init"]["lin"] for r in rs]); g["lin_end"] = gstats([r["end"]["lin"] for r in rs]); g["nl_init"] = gstats([r["init"]["nl"] for r in rs]); g["nl_end"] = gstats([r["end"]["nl"] for r in rs])
        g["gain_h_cv_init"] = gstats([r["gain_cv"]["h_init"] for r in rs]); g["gain_h_cv_end"] = gstats([r["gain_cv"]["h_end"] for r in rs])
        g["gain_v_cv_init"] = gstats([r["gain_cv"]["v_init"] for r in rs]); g["gain_v_cv_end"] = gstats([r["gain_cv"]["v_end"] for r in rs])
        g["per_flip_end"] = gstats([r["end"]["per_flip"] / r["init"]["per_flip"] for r in rs]); g["flips_end"] = gstats([r["end"]["flips"] / r["init"]["flips"] for r in rs])
        us = [r["uniform"] for r in rs if r.get("uniform")]
        g["uniform"] = dict(n=len(us), k_e=gstats([u["k_e_e_tot"] for u in us]), rms_e=gstats([u["rms_e"] for u in us]), k_f=gstats([u["k_f_f_exact"] for u in us]), end_over_init=gstats([u["end_over_init"] for u in us]),
                            min_over_init=gstats([u["min_over_init"] for u in us]), uniform_share_of_init=gstats([u["uniform_share_of_init"] for u in us]), disorder_end_over_circuit_init=gstats([u["disorder_end_over_circuit_init"] for u in us]),
                            disorder_share_end=gstats([u["disorder_share_end"] for u in us]), diff_rms=gstats([u["circuit_minus_uniform_rms_over_init"] for u in us]), n_monotone=int(sum(1 for u in us if u.get("uniform_monotone"))),
                            n_offdiag=int(sum(1 for u in us if u.get("uniform_monotone") is not None)),
                            corr_disorder_gain_cv=gstats([u["corr_disorder_vs_gain_cv"] for u in us])) if us else None
        g["f_exact_end"] = gstats([r["end"]["f_exact"] for r in rs]); g["q_v_end"] = gstats([r["end"]["q_v"] for r in rs]); g["q_h_end"] = gstats([r["end"]["q_h"] for r in rs])
        g["n_ordered"] = gstats([r["features"]["n_ordered"] for r in rs]); g["n_departed"] = gstats([r["features"]["n_departed"] for r in rs])
        g["n_breaks"] = gstats([r["features"]["n_breaks"] for r in rs]); g["n_matched"] = gstats([r["features"]["n_matched"] for r in rs])
        g["n_breaks_matched"] = gstats([r["features"]["n_breaks_matched"] for r in rs]); g["frac_after_more_negative"] = gstats([r["features"]["n_after_more_negative"] / max(r["features"]["n_breaks"], 1) for r in rs])
        g["n_matched_strict"] = gstats([r["features"]["n_matched_strict"] for r in rs]); g["matched_pairs_strict"] = [r["features"]["matched_pairs_strict"] for r in rs]
        g["n_accepted"] = gstats([r["features"]["n_accepted"] for r in rs]); g["n_accepted_matched"] = gstats([r["features"]["n_accepted_matched"] for r in rs])
        g["n_accepted_matched_strict"] = gstats([r["features"]["n_accepted_matched_strict"] for r in rs]); g["n_accepted_unmatched_strict"] = gstats([r["features"]["n_accepted_unmatched_strict"] for r in rs])
        g["accepted_pairs"] = [r["features"]["accepted_pairs"] for r in rs]; g["accepted_pairs_strict"] = [r["features"]["accepted_pairs_strict"] for r in rs]; g["accepted_order_ok"] = [r["features"]["accepted_order_ok"] for r in rs]
        g["formula_top8_full_rms"] = gstats([r["formula"]["top8"]["full_rms"] for r in rs]); g["formula_top8_linear_rms"] = gstats([r["formula"]["top8"]["linear_rms"] for r in rs])
        g["formula_top8_full_end"] = gstats([r["formula"]["top8"]["full_end"] for r in rs]); g["formula_meas_end"] = gstats([r["formula"]["top8"]["meas_end"] for r in rs])
        g["formula_pair1_full_rms"] = gstats([r["formula"]["pair1"]["full_rms"] for r in rs])
        g["formula_node_rms"] = gstats([r["formula"].get("node", {}).get("rms") for r in rs]); g["formula_node_end"] = gstats([r["formula"].get("node", {}).get("end") for r in rs])
        g["onset_pred_node"] = {f"p{j}": gstats([o.get("onset_pred_node") for r in rs for o in r["onsets"] if o["pair"] == j and o["departed"]]) for j in range(1, N_PAIRS + 1)}
        g["e_end_pairs"] = {f"p{j}": gstats([o["e_end"] for r in rs for o in r["onsets"] if o["pair"] == j]) for j in range(1, N_PAIRS + 1)}
        g["matched_pairs"] = [r["features"]["matched_pairs"] for r in rs]; g["order_ok"] = [r["features"]["order_ok"] for r in rs]
        wins = [w for r in rs for w in r["features"]["windows"] if w.get("status") == "ok"]
        g["windows"] = dict(n=len(wins), n_significant=int(sum(1 for w in wins if w.get("significant"))), n_within_band=int(sum(1 for w in wins if w.get("within_band"))),
                            n_after_more_negative=int(sum(1 for w in wins if w.get("after_more_negative"))), kink_minus_onset_pred=gstats([w.get("kink_minus_onset_pred") for w in wins]),
                            kink_minus_one=gstats([w.get("kink_minus_one") for w in wins]), kink_minus_chi_peak=gstats([w.get("kink_minus_chi_peak") for w in wins]),
                            kink_minus_onset_node=gstats([w.get("kink_minus_onset_node") for w in wins]), n_within_band_node=int(sum(1 for w in wins if w.get("within_band_node"))),
                            kink_minus_onset_node_ws=gstats([w.get("kink_minus_onset_node_ws") for w in wins]), kinks=[(w["pair"], w.get("kink_w"), w.get("onset_pred_node"), w.get("z")) for w in wins])
        g["departure_steps"] = {f"p{j}": gstats([o["dep_step"] for r in rs for o in r["onsets"] if o["pair"] == j and o["departed"]]) for j in range(1, N_PAIRS + 1)}
        g["rise_widths"] = {f"p{j}": gstats([o.get("rise_width_steps") for r in rs for o in r["onsets"] if o["pair"] == j and o["departed"]]) for j in range(1, N_PAIRS + 1)}
        g["onset_pred"] = {f"p{j}": gstats([o.get("onset_pred_weff") for r in rs for o in r["onsets"] if o["pair"] == j and o["departed"]]) for j in range(1, N_PAIRS + 1)}
        summ[key] = g
    verdict = verdicts(summ)
    jdump(dict(rows={k: {kk: vv for kk, vv in r.items() if kk != "_series"} for k, r in rows.items()}, groups=summ, verdict=verdict, written=utcnow()), ROOT / "analysis.json")
    jdump({k: r["_series"] for k, r in rows.items()}, ROOT / "series.json")
    write_tables(summ, rows, verdict)
    for key, g in summ.items():
        ke = g.get("k_lin_e_tot"); kf = g.get("k_flips_f_exact"); rm = g.get("rms_lin_e_tot")
        print(f"{key:16s} n {g['n']} k_e(e_tot) {ke['mean'] if ke else float('nan'):.2f} rms {rm['mean'] if rm else float('nan'):.3f} k_f(f_exact) {kf['mean'] if kf else float('nan'):.2f} "
              f"sigma {g['sigma_init']['mean']:.2e} -> {g['sigma_end']['mean']:.2e} e_tot_end {g['e_tot_end']['mean']:.3f} share8 {g['share_top8_end']['mean'] if g['share_top8_end'] else float('nan'):.2f} "
              f"ordered {g['n_ordered']['mean']:.1f} breaks {g['n_breaks']['mean']:.1f} matched {g['n_matched']['mean']:.1f}")


def verdicts(summ):
    """The declared clauses against the groups."""
    out = {}
    for key, g in summ.items():
        if g["arm"] != "paper":
            continue
        ke = g.get("k_lin_e_tot"); kf = g.get("k_flips_f_exact"); rm = g.get("rms_lin_e_tot"); pf = g.get("end_per_flip")
        out[key] = dict(k_e_in_band=bool(ke and 1.8 <= ke["mean"] <= 2.4), k_e=ke, k_f_in_band=bool(kf and 0.95 <= kf["mean"] <= 1.15), k_f=kf,
                        residual_ok=bool(rm and rm["mean"] < 0.04), rms=rm, per_flip_falls=bool(pf and pf["mean"] < 1.0), per_flip_end=pf,
                        n_ordered=g["n_ordered"], n_matched=g["n_matched"], n_breaks=g["n_breaks"], order_ok=g["order_ok"], windows=g["windows"],
                        n_accepted=g["n_accepted"], n_accepted_matched_strict=g["n_accepted_matched_strict"], n_accepted_unmatched_strict=g["n_accepted_unmatched_strict"], accepted_order_ok=g["accepted_order_ok"],
                        formula_top8_full_rms=g["formula_top8_full_rms"], formula_top8_linear_rms=g["formula_top8_linear_rms"])
    for key, g in summ.items():
        if g["arm"] != "rbm_1t":
            continue
        kf = g.get("k_flips_f_exact")
        circ = summ.get(key.replace("rbm_1t", "paper"))
        out[key] = dict(lin_zero=bool(g["lin_absmax"]["mean"] < 1e-12), lin_absmax=g["lin_absmax"], sigma_not_falling=bool(g["sigma_change"]["mean"] >= 0), sigma_change=g["sigma_change"],
                        sigma_init=g["sigma_init"], sigma_end=g["sigma_end"], decade_under_circuit=bool(circ and g["sigma_end"]["mean"] * 10 < circ["sigma_end"]["mean"]),
                        circuit_sigma_end=circ["sigma_end"] if circ else None, k_f_in_band=bool(kf and 0.95 <= kf["mean"] <= 1.15), k_f=kf, n_ordered=g["n_ordered"])
    return out


def f3(x, fmt="{:.3g}"):
    if x is None:
        return "-"
    if isinstance(x, dict):
        return fmt.format(x["mean"]) + (f" ({fmt.format(x['min'])} to {fmt.format(x['max'])})" if x["n"] > 1 else "")
    return fmt.format(x)


def write_tables(summ, rows, verdict):
    L = ["# Tables (task clln-e4-rkm-mnist-law; written " + utcnow() + ")", "", "## Part 1: the law on real data (per shape and arm; mean (min to max) over seeds; analysis.json groups)", "",
         "| shape | arm | n | k_e on e_tot (lin) | rms | k_e on e_top8 | k_e pred onset / sat | k_f on f_exact | rms | k_f on f_top8 | per flip end / init | sigma init -> end | e_tot end | top-8 share | f_exact end |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in summ.items():
        co = g["coefficients"]
        L.append(f"| {g['shape']} | {g['arm']} | {g['n']} | {f3(g.get('k_lin_e_tot'))} | {f3(g.get('rms_lin_e_tot'))} | {f3(g.get('k_lin_e_top8'))} | {co['k_e_onset']:.2f} / {co['k_e_saturated']:.2f} | "
                 f"{f3(g.get('k_flips_f_exact'))} | {f3(g.get('rms_flips_f_exact'))} | {f3(g.get('k_flips_f_top8'))} | {f3(g.get('end_per_flip'))} | {f3(g['sigma_init'], '{:.2e}')} -> {f3(g['sigma_end'], '{:.2e}')} | "
                 f"{f3(g['e_tot_end'])} | {f3(g['share_top8_end'])} | {f3(g['f_exact_end'])} |")
    L += ["", "## Part 2: the features (per shape and arm)", "", "| shape | arm | n | modes ordered (e_k > 0.02 at the end) | departed | declared breaks (|z| > 3) | accepted onsets (amendment 1) | accepted matched strict | accepted unmatched strict | order | per-mode windows: n, significant, kink minus uniform onset, kink minus node onset, within 0.15 of the node onset | departure steps p1..p4 | e_k end p1..p4 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in summ.items():
        w = g["windows"]; ds = g["departure_steps"]; ee = g["e_end_pairs"]
        L.append(f"| {g['shape']} | {g['arm']} | {g['n']} | {f3(g['n_ordered'], '{:.1f}')} | {f3(g['n_departed'], '{:.1f}')} | {f3(g['n_breaks'], '{:.1f}')} | {f3(g['n_accepted'], '{:.1f}')} | {f3(g['n_accepted_matched_strict'], '{:.1f}')} | "
                 f"{f3(g['n_accepted_unmatched_strict'], '{:.1f}')} | {g['accepted_order_ok']} | {w['n']}, {w['n_significant']}, {f3(w['kink_minus_onset_pred'])}, {f3(w['kink_minus_onset_node'])}, {w['n_within_band_node']} | "
                 + ", ".join(f3(ds.get(f'p{j}'), '{:.0f}') for j in range(1, 5)) + " | " + ", ".join(f3(ee.get(f'p{j}'), '{:.3f}') for j in range(1, 5)) + " |")
    L += ["", "## Part 1 b: the derivation's forms on the rows' own series (rms against sigma_lin / init, the endpoints): the uniform full form on the top eight pairs, its first-order form, the per-node form (amendment 1)", "", "| shape | arm | n | uniform full form rms | first-order form rms | uniform full form end | per-node form rms | per-node form end | measured end | pair-1-only uniform full form rms |", "|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in summ.items():
        L.append(f"| {g['shape']} | {g['arm']} | {g['n']} | {f3(g['formula_top8_full_rms'])} | {f3(g['formula_top8_linear_rms'])} | {f3(g['formula_top8_full_end'])} | {f3(g['formula_node_rms'])} | {f3(g['formula_node_end'])} | {f3(g['formula_meas_end'])} | {f3(g['formula_pair1_full_rms'])} |")
    L += ["", "## Part 3: the entropy production's parts and the gain spread (per shape and arm; per spin per sweep)", "", "| shape | arm | n | sigma init | sigma end | linearized init | linearized end | comparator residual init | residual end | gain cv hidden init -> end | gain cv visible init -> end | flips end / init | per flip end / init |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in summ.items():
        L.append(f"| {g['shape']} | {g['arm']} | {g['n']} | {f3(g['sigma_init'], '{:.2e}')} | {f3(g['sigma_end'], '{:.2e}')} | {f3(g['lin_init'], '{:.2e}')} | {f3(g['lin_end'], '{:.2e}')} | {f3(g['nl_init'], '{:.2e}')} | {f3(g['nl_end'], '{:.2e}')} | "
                 f"{f3(g['gain_h_cv_init'], '{:.3f}')} -> {f3(g['gain_h_cv_end'], '{:.3f}')} | {f3(g['gain_v_cv_init'], '{:.3f}')} -> {f3(g['gain_v_cv_end'], '{:.3f}')} | {f3(g['flips_end'], '{:.3f}')} | {f3(g['per_flip_end'], '{:.3f}')} |")
    L += ["", "## Part 1 c (amendment 3): the circuit's W read by the uniform-gain two-temperature chain (the per-node gain spread removed; rows carrying the companion reading)", "",
          "| shape | arm | n | uniform chain: k_e on e_tot | rms | k_f on f_exact | heat end / init (uniform) | min / init | uniform heat at init over the circuit's | disorder part at the end over the circuit's init | disorder share of the circuit's end heat | rows with a monotone uniform heat | corr(disorder, gain cv^2) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, g in summ.items():
        u = g.get("uniform")
        if not u:
            continue
        L.append(f"| {g['shape']} | {g['arm']} | {u['n']} | {f3(u['k_e'])} | {f3(u['rms_e'])} | {f3(u['k_f'])} | {f3(u['end_over_init'])} | {f3(u['min_over_init'])} | {f3(u['uniform_share_of_init'])} | {f3(u['disorder_end_over_circuit_init'])} | {f3(u['disorder_share_end'])} | {u['n_monotone']} of {u['n_offdiag']} | {f3(u['corr_disorder_gain_cv'])} |")
    L += ["", "## Verdicts (declared.json clauses)", "", "```", json.dumps(verdict, indent=1, default=str), "```", ""]
    (ROOT / "tables.md").write_text("\n".join(L))


# ---------------------------------------------------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------------------------------------------------
def cmd_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    an = jload(ROOT / "analysis.json"); ser = jload(ROOT / "series.json")
    fig_dir = ROOT / "figures"; fig_dir.mkdir(exist_ok=True)
    rows = an["rows"]
    shapes = [sh for sh in SHAPES if any(r["shape"] == sh for r in rows.values())]

    def pick(shape, arm):
        ids = sorted([k for k, r in rows.items() if r["shape"] == shape and r["arm"] == arm], key=lambda k: rows[k]["seed"])
        return ids[0] if ids else None

    nc = len(shapes)
    # Figure 1: the heat and the flips against the training step with the feature onsets marked (the lowest seed per shape; the control dotted)
    fig, axes = plt.subplots(2, nc, figsize=(4.6 * nc, 8), sharex="col", squeeze=False)
    for ci, shape in enumerate(shapes):
        kc = pick(shape, "paper"); kr = pick(shape, "rbm_1t")
        ax = axes[0, ci]; ax2 = axes[1, ci]
        if kc:
            r = rows[kc]; S = ser[kc]; st = np.array(S["step"]) + 10.0; lin = np.array(S["lin"]); fl = np.array(S["flips"]); sg = np.array(S["sigma"])
            ax.plot(st, lin / lin[0], "-", color="C0", label=f"circuit s{r['seed']}: heat sigma_lin / init")
            ax.plot(st, sg / sg[0], "-", color="C9", lw=0.8, label="circuit: total sigma / init")
            ax.plot(st, np.array(S["e_tot"]), "-", color="C3", label="circuit: ordered energy e_tot")
            for o in r["onsets"]:
                if o["departed"]:
                    ax.axvline(o["dep_step"] + 10.0, color="gray", lw=0.6, alpha=0.7); ax.text(o["dep_step"] + 10.0, 1.02, f"p{o['pair']}", fontsize=7, rotation=90, va="bottom")
            for bb in r["features"]["accepted"]:
                ax.axvline(bb["step"] + 10.0, color="C2" if bb.get("matched_strict") else "C1", lw=1.2, ls="--", alpha=0.9)
            ax2.plot(st, fl / fl[0], "-", color="C0", label=f"circuit s{r['seed']}: flips per sweep / init")
            ax2.plot(st, np.array(S["f_exact"]), "-", color="C3", label="circuit: frozen fraction f_exact")
        if kr:
            r = rows[kr]; S = ser[kr]; st = np.array(S["step"]) + 10.0; sg = np.array(S["sigma"]); fl = np.array(S["flips"])
            ref = rows[kc]["init"]["sigma"] if kc else sg[0]
            ax.plot(st, sg / ref, ":", color="k", label=f"control s{r['seed']}: total sigma / circuit init (linearized part 0)")
            ax2.plot(st, fl / fl[0], ":", color="k", label="control: flips / init"); ax2.plot(st, np.array(S["f_exact"]), ":", color="C3", label="control: f_exact")
        ax.set_xscale("log"); ax.set_title(f"{shape}: heat and ordered energy; gray = pair departures, dashed = accepted onsets (green matched)", fontsize=7)
        ax2.set_xlabel("training update + 10 (log)"); ax.set_ylim(-0.05, 1.3); ax2.set_ylim(-0.05, 1.15); ax.legend(fontsize=5.5); ax2.legend(fontsize=5.5)
    fig.suptitle("Heat and flips through learning on binarized MNIST (circuit solid, one-temperature probit control dotted)")
    fig.tight_layout(); fig.savefig(fig_dir / "heat_flips_vs_step.png", dpi=130); plt.close(fig)
    # Figure 2: the law: heat / init against e_tot and flips / init against f_exact, every row
    fig, axes = plt.subplots(2, nc, figsize=(4.6 * nc, 8), squeeze=False)
    for ci, shape in enumerate(shapes):
        for k, r in rows.items():
            if r["shape"] != shape:
                continue
            S = ser[k]; lin = np.array(S["lin"]); fl = np.array(S["flips"]); sg = np.array(S["sigma"])
            if r["arm"] == "paper":
                axes[0, ci].plot(S["e_tot"], lin / lin[0], ".", ms=3, color="C%d" % r["seed"], alpha=0.6, label=f"circuit s{r['seed']}: sigma_lin / init")
            else:
                ref = rows[pick(shape, "paper")]["init"]["sigma"] if pick(shape, "paper") else sg[0]
                axes[0, ci].plot(S["e_tot"], sg / ref, "x", ms=3, color="k", alpha=0.6, label=f"control s{r['seed']}: total sigma / circuit init")
            axes[1, ci].plot(S["f_exact"], fl / fl[0], "." if r["arm"] == "paper" else "x", ms=3, color=("C%d" % r["seed"]) if r["arm"] == "paper" else "k", alpha=0.6, label=f"{r['arm']} s{r['seed']}")
        e = np.linspace(0, 0.75, 10); axes[0, ci].plot(e, 1 - 1.8 * e, "--", color="gray", lw=0.8); axes[0, ci].plot(e, 1 - 2.4 * e, "--", color="gray", lw=0.8, label="1 - k e, k 1.8 and 2.4 (declared band)")
        axes[0, ci].plot(e, 1 - 1.25 * e, "-.", color="gray", lw=0.8, label="1 - 1.25 e")
        f = np.linspace(0, 1.0, 10); axes[1, ci].plot(f, 1 - f, "--", color="gray", lw=0.8, label="1 - f")
        axes[0, ci].set_title(f"{shape}: heat / init against the total ordered energy", fontsize=8); axes[0, ci].set_xlabel("e_tot (all singular pairs)"); axes[0, ci].set_ylabel("sigma_lin / init")
        axes[1, ci].set_title(f"{shape}: flips / init against the exact frozen fraction", fontsize=8); axes[1, ci].set_xlabel("f_exact"); axes[1, ci].set_ylabel("flips per sweep / init")
        axes[0, ci].legend(fontsize=5.5); axes[1, ci].legend(fontsize=5.5); axes[0, ci].set_ylim(-0.1, 1.3); axes[1, ci].set_ylim(-0.1, 1.2)
    fig.suptitle("The law on real data: every row's series against its own ordered energy and frozen fraction")
    fig.tight_layout(); fig.savefig(fig_dir / "law_scatter.png", dpi=130); plt.close(fig)
    # Figure 3: the per-pair ordered energies against the step (the lowest-seed circuit row per shape)
    fig, axes = plt.subplots(1, nc, figsize=(4.6 * nc, 4.2), squeeze=False)
    for ci, shape in enumerate(shapes):
        kc = pick(shape, "paper")
        if not kc:
            continue
        S = ser[kc]; st = np.array(S["step"]) + 10.0; E = np.array(S["e"])
        for j in range(E.shape[1]):
            axes[0, ci].plot(st, E[:, j], label=f"pair {j + 1}")
        axes[0, ci].plot(st, np.array(S["e_tot"]), "k--", lw=1, label="e_tot (all pairs)")
        axes[0, ci].set_xscale("log"); axes[0, ci].set_title(f"{shape}: ordered energy per singular pair (circuit s{rows[kc]['seed']})", fontsize=8); axes[0, ci].set_xlabel("training update + 10 (log)"); axes[0, ci].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(fig_dir / "ordered_energies.png", dpi=130); plt.close(fig)
    # Figure 4: the per-mode windows: heat against w_eff along u_k with the break and the predicted onsets (the lowest-seed circuit row, pairs 1 and 2)
    fig, axes = plt.subplots(2, nc, figsize=(4.6 * nc, 8), squeeze=False)
    for ci, shape in enumerate(shapes):
        kc = pick(shape, "paper")
        if not kc:
            continue
        r = rows[kc]; S = ser[kc]; lin = np.array(S["lin"]); y = lin / lin[0]; W = np.array(S["weff"])
        wins = [w for w in r["features"]["windows"] if w.get("status") == "ok"][:2]
        for ri, w in enumerate(wins):
            ax = axes[ri, ci]; j = w["pair"] - 1; sl = slice(w["i0"], w["i1"] + 1)
            ax.plot(W[sl, j], y[sl], ".-", ms=3, lw=0.6, label=f"heat / init in the pair-{w['pair']} window")
            ax.axvline(w["kink_w"], color="C3", label=f"break {w['kink_w']:.3f} (z {w['z']:.0f})")
            if w.get("onset_pred_node") is not None:
                ax.axvline(w["onset_pred_node"], color="C2", ls="--", label=f"node-weighted onset {w['onset_pred_node']:.3f}")
            ax.axvline(w["onset_pred"], color="C4", ls="--", lw=0.8, label=f"uniform onset {w['onset_pred']:.3f}")
            ax.axvline(w["chi_peak_weff"], color="C1", ls=":", lw=0.8, label=f"chi peak {w['chi_peak_weff']:.3f}")
            ax.axvline(1.0, color="gray", ls=":", lw=0.6); ax.set_title(f"{shape}: pair {w['pair']} (circuit s{r['seed']})", fontsize=8); ax.set_xlabel(f"w_eff along u{w['pair']}"); ax.legend(fontsize=5.5)
    fig.suptitle("Per-mode windows: the heat against the mode's effective coupling, the detected break, the mean-field onsets (uniform and node-weighted) and the chi peak")
    fig.tight_layout(); fig.savefig(fig_dir / "mode_windows.png", dpi=120); plt.close(fig)
    print("figures", fig_dir)


# ---------------------------------------------------------------------------------------------------------------------
# coord, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_mnist_law_agent",
             task="clln-edges E4 (task clln-e4-rkm-mnist-law): the heat law and the feature count of the binarized Kirchhoff machine on binarized MNIST; CPU only, two single-thread torch lanes on logical cores 15 and 16, no GPU process",
             proc_pattern="e4_rkm_mnist_law.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8, note="the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores 15 and 16 (coordinator's brief); nothing on 9-11, 25-27 (the 28x28 replica), 0, 2, 3, 5, 17, 18 (effort 2), 7, 8, 12, 13, 14, 22, 23, 24, 28, 29 (the sibling RKM scouts), 4, 6 (a landing)"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM question on real data (whether the dissipation counts the learned features); rows costed in results/e4_rkm_mnist_law/bench.json")
    jdump(d, COORD); print("coord", COORD)


def cmd_status(a):
    done = finished_rows(); live = [p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" not in open(p).read()]
    print(f"done {len(done)} live {len(live)} {live}")


def main(argv=None):
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=list(SHAPES)); p.add_argument("--arms", nargs="+", default=list(ARMS)); p.add_argument("--steps", type=int, default=200)
    sub.add_parser("declare")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default="")
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", default="paper"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=None)
    p.add_argument("--tag", default=""); p.add_argument("--fresh", action="store_true")
    sub.add_parser("rows"); sub.add_parser("analyze"); sub.add_parser("figures"); sub.add_parser("status")
    p = sub.add_parser("coord"); p.add_argument("--cores", type=int, default=2)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    {"data": cmd_data, "bench": cmd_bench, "declare": cmd_declare, "amend": cmd_amend, "run": cmd_run, "rows": cmd_rows, "analyze": cmd_analyze, "figures": cmd_figures,
     "status": cmd_status, "coord": cmd_coord}[a.cmd](a)


if __name__ == "__main__":
    main()
