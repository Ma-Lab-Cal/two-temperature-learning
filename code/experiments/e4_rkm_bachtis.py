"""Task clln-e4-rkm-bachtis: the binarized Kirchhoff machine's cascade at Bachtis's sizes (RESEARCH_PLAN.md effort 4 Q4; the smallest
extension of the collapse scout's driver experiments/e4_rkm_collapse.py, whose machinery this module installs under its own results root).

The question. The collapse scout (results/e4_rkm_collapse, N = sqrt(N_v N_h) 14 to 708, N_v at most 196) found the cascade's first
transition at the mean-field critical coupling on every size with no mean-field finite-size scaling (the peak exponent b 0.00 to 0.07).
Bachtis et al. (arXiv 2405.14689) reported their collapse at N_v 196 to 3136 with N_h growing alongside. This task runs the same two
machines (the paper's binarized Kirchhoff machine and the +-1 RBM control) at N_h = N_v on planted data at N_v 500, 1000 and 2000 and on
binarized MNIST 28x28 (N_v 784), at a rate 10x below the scout's with a chi series dense through the first transition, and adds the
hidden-layer magnetizations and their susceptibility along the tracked directions (the right singular vectors paired with u_alpha).

What is new over the collapse driver (everything else is the scout's, imported):
  datasets  planted500 / planted1000 / planted2000 (the scout's generator with the SAME c = (0.6, 0.5, 0.35, 0.25) and noise 0.6: the
            per-pixel statistics are those of planted20 and planted80, so the covariance eigenvalues of the planted modes grow in
            proportion to N_v, as an image's coherent modes do with its resolution; the spectra are recorded per set) and mnist28
            (pool 1, N_v 784, the scout's threshold and balanced draw)
  sizes     N_h = N_v (the main ladder N 500, 1000, 2000; mnist28 at N_h 784); Part 4 re-runs the scout's mnist14 N_h 640 and 2560 rows
  rate      RATE_FACTOR (0.1) times the scout's sized rates; the pilot (seed 0, 2000 updates, chi every 10) sets the dense window and
            the budget per dataset (`schedule_from_pilot`)
  init      the RBM's init sigma0 is set per size so that its random bulk edge sigma0 (sqrt(N_v) + sqrt(N_h)) equals the circuit's
            scale-free init bulk w_eff, 2 sqrt(beta) = 0.632 (the scout's 0.01 at N 1000 within 1 percent); at the scout's fixed 0.01
            the RBM at N 2000 would start at a bulk coupling of 0.89, inside the critical region
  hidden    `Run.chi_and_tau` also tracks m^h_alpha = (y / half) . v_alpha / N_h along the right singular vectors paired with the tracked
            u_alpha: chih (N_h var), the connected chiabsh, mabsh, tauh, binderh (columns `*h_u<i>`)
  cost      the twin network's dissipation in closed form (no (B, N_v, N_h) temporary: 8 GB at N 2000 with 256 rows) and the random
            bulk edge from 8 draws instead of 200 above 2e5 couplings
  analysis  the scout's collapse fits (`e4_rkm_collapse.collapse_group`) on the new ladder alone and pooled with the scout's tracked rows,
            per direction (u1, data mode 1), per quantity (chi, chiabs, the hidden chih and chiabsh, tau), 50 bootstrap draws

Commands (results under results/e4_rkm_bachtis/):
  data | bench | pilot --dataset D --arm A | declare | amend | run | queue | analyze | figures | coord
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
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402

EXP = "e4_rkm_bachtis"
ROOT = results_dir(EXP)
SCOUT_ROOT = results_dir("e4_rkm_collapse")
COORD = Path("coord/clln_edges_rkm_bachtis_agent.json")
K_MODES, N_TRACK = base.K_MODES, base.N_TRACK
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

RATE_FACTOR = 0.1
BULK_WEFF_INIT = 2.0 * math.sqrt(0.1)          # the circuit's init bulk w_eff at N_h = N_v: sqrt(beta) (1 + sqrt(N_h / N_v)) with beta 0.1
LARGE_COUPLINGS = 2e5                          # above this many couplings the random bulk edge is read from 8 draws, not 200

NEW_DATASETS = {
    "planted500": dict(kind="planted", n_v=500, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    "planted1000": dict(kind="planted", n_v=1000, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    "planted2000": dict(kind="planted", n_v=2000, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    "mnist28": dict(kind="mnist", pool=1, n_v=784),
}
SIZES = {"planted500": [500], "planted1000": [1000], "planted2000": [2000], "mnist28": [784], "mnist14": [640, 2560]}
LADDER = ["planted500", "planted1000", "planted2000"]
PILOT_STEPS = 2000

SETTING = dict(C.SETTING)
SETTING.update(sizes=SIZES, seeds=[0, 1, 2], steps=20000, steps_mnist=30000, every=25, chi_every=250,
               chi_schedule=[(1500, 25), (3000, 50)], chi_dense_every=10,
               # per dataset, from the pilot (`schedule_from_pilot`, written by `pilot` into pilots/schedule.json and read by `run`)
               rbm_sigma0_rule="bulk_weff_init", rbm_sigma0_fixed_for=["mnist14"])
ARMS = C.ARMS

_ORIG = {}


def install():
    """Move the collapse driver's root, coordination file and dataset table to this task's (never at import: the test modules share one process)."""
    if _ORIG:
        return
    _ORIG.update(ROOT=C.ROOT, COORD=C.COORD, DATASETS=dict(C.DATASETS), bulk_edge_mc=rkm.bulk_edge_mc)
    C.ROOT = ROOT; C.COORD = COORD; C.DATASETS.update(NEW_DATASETS)
    orig = _ORIG["bulk_edge_mc"]

    def bulk_edge_mc(sigma, n_v, n_h, n_draws=200, seed=0):
        return orig(sigma, n_v, n_h, n_draws=min(n_draws, 8) if n_v * n_h > LARGE_COUPLINGS else n_draws, seed=seed)
    rkm.bulk_edge_mc = bulk_edge_mc


def restore():
    if not _ORIG:
        return
    C.ROOT = _ORIG["ROOT"]; C.COORD = _ORIG["COORD"]; rkm.bulk_edge_mc = _ORIG["bulk_edge_mc"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    _ORIG.clear()


# ---------------------------------------------------------------------------------------------------------------------
# rates, init and schedules
# ---------------------------------------------------------------------------------------------------------------------
def rates_path():
    return ROOT / "rates.json"


def get_rates():
    if rates_path().exists():
        return jload(rates_path())
    r = {name: {arm: RATE_FACTOR * C.SCOUT_RATES[arm] for arm in ARMS} for name in list(C.DATASETS) + list(NEW_DATASETS)}
    jdump(dict(r, _rule=f"{RATE_FACTOR} x the collapse scout's sized rates (results/e4_rkm_collapse/rates.json) on every dataset"), rates_path())
    return r


def rbm_sigma0(n_v, n_h, dataset, setting):
    """The RBM's init scale: the scout's fixed value on the datasets named in rbm_sigma0_fixed_for, else the size rule (the module docstring)."""
    if dataset in setting.get("rbm_sigma0_fixed_for", []):
        return setting["rbm_sigma0"]
    return BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(n_h))


def schedule_from_pilot(dep, pilot_steps=PILOT_STEPS, dense_every=10):
    """The chi cadence and the budget from a pilot's departures [m, 1, 2, 3, 4] (steps or None):
    dense every `dense_every` until 2x the first covariance mode's departure (at least 500, at most the pilot), then every 25 to 2x that,
    every 50 to 2x that again, every 250 after; the budget 3x the last departed mode's step (at least 5000) rounded up to 1000, capped at
    the scout's (20000 planted, 30000 mnist) and read by `run` per dataset. Modes that did not depart within the pilot keep the scout's budget."""
    first_cov = dep[1] if dep[1] else (dep[0] if dep[0] else pilot_steps)
    t1 = int(min(max(2 * first_cov, 500), pilot_steps))
    sched = [(t1, dense_every), (2 * t1, 25), (4 * t1, 50)]
    departed = [d for d in dep[:4] if d]
    if len(departed) == 4:
        budget = int(math.ceil(max(5000, 3 * max(departed)) / 1000.0) * 1000)
    else:
        budget = None
    return dict(chi_schedule=sched, budget=budget, first_cov_departure=first_cov, departures=dep)


def schedule_path():
    return ROOT / "pilots" / "schedule.json"


def run_setting(dataset, nh, seed_setting=None, arm=None, tag=""):
    """The per-run setting: the scout's with this dataset's and arm's chi schedule and budget from the pilot (schedule.json) when present
    (amendment 1: per arm, keyed "<dataset>_<arm>"; a dataset-level entry is the fallback)."""
    S = dict(seed_setting or SETTING)
    sp = schedule_path()
    if sp.exists():
        allsch = jload(sp); sch = allsch.get(f"{dataset}_{arm}_{tag}") if (arm and tag) else None
        sch = sch or (allsch.get(f"{dataset}_{arm}") if arm else None) or allsch.get(dataset)
        if sch:
            S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]
            if sch.get("budget"):
                S["steps"] = S["steps_mnist"] = int(sch["budget"])
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = rbm_sigma0(n_v, nh, dataset, S)
    return S


# ---------------------------------------------------------------------------------------------------------------------
# the run: the scout's with the hidden-layer susceptibility and the closed-form dissipation
# ---------------------------------------------------------------------------------------------------------------------
class Run(C.Run):
    def chi_and_tau(self, U, k, V=None):
        """The scout's visible quantities along u_1..u_k plus the hidden ones along the paired right singular vectors v_1..v_k."""
        m = self.model; S = self.setting; B = S["chi_chains"]; n = S["chi_sweeps"]
        gen = torch.Generator(device=self.device).manual_seed(777 + self.seed)
        idx = self.rng.choice(self.X.shape[0], B, replace=True); x = self.X[idx].clone()
        Uk = torch.tensor(U[:, :k], device=self.device, dtype=self.X.dtype)
        Vk = torch.tensor(V[:, :k], device=self.device, dtype=self.X.dtype) if V is not None else None
        ms = []; mh = []
        for t in range(n):
            x, y = m.gibbs(x, 1, gen)
            ms.append(((x / self.half) @ Uk / self.n_v))
            if Vk is not None:
                mh.append(((y / self.half) @ Vk / self.nh))
        M = torch.stack(ms).cpu().numpy(); burn = n // 4
        out = self._moments(M, burn, k, self.n_v)
        if Vk is not None:
            Mh = torch.stack(mh).cpu().numpy()
            out["hidden"] = self._moments(Mh, burn, k, self.nh)
            out["cross"] = self._cross(M, Mh, burn, k, self.n_v, self.nh)
        return out

    @staticmethod
    def _cross(M, Mh, burn, k, n_v, n_h):
        """Task clln-e4-rkm-closure: the cross-covariance of the visible and hidden amplitudes along each tracked pair (u_i, v_i), pooled over the kept
        sweeps and chains in the estimator's own pairing (m_h after the hidden half step, m_v after the visible one that follows it): cvh = sqrt(N_v N_h)
        cov(m_v, m_h), so that cov(q_v, q_h) in unit-vector units is sqrt(N_v N_h) cvh (as var(q_v) = N_v chi); cvhabs the same folded by the sign of m_v
        (the within-well cross term, the partner of chiabs); corrvh the correlation. The landed rows carry none of these columns."""
        Mf = M[burn:].reshape(-1, k); Hf = Mh[burn:].reshape(-1, k)
        dv = Mf - Mf.mean(0); dh = Hf - Hf.mean(0)
        cov = (dv * dh).mean(0); sd = np.sqrt(np.maximum((dv ** 2).mean(0) * (dh ** 2).mean(0), 1e-300))
        sgn = np.sign(Mf); av = np.abs(Mf); sh = sgn * Hf
        cov_abs = (av * sh).mean(0) - av.mean(0) * sh.mean(0)
        root = math.sqrt(n_v * n_h)
        return dict(cvh=(root * cov).tolist(), cvhabs=(root * cov_abs).tolist(), corrvh=(cov / sd).tolist())

    @staticmethod
    def _moments(M, burn, k, n_layer):
        Mf = M[burn:].reshape(-1, k)
        chi = n_layer * Mf.var(0)
        tau = [rkm.integrated_autocorr(M[burn:, :, al]) for al in range(k)]
        mabs = np.abs(Mf).mean(0); mmean = Mf.mean(0); m2 = (Mf ** 2).mean(0); m4 = (Mf ** 4).mean(0)
        return dict(chi=chi.tolist(), tau=tau, mabs=mabs.tolist(), binder=(m4 / np.maximum(m2 * m2, 1e-30)).tolist(), mmean=mmean.tolist(),
                    m2=m2.tolist(), m4=m4.tolist(), chiabs=(n_layer * (m2 - mabs * mabs)).tolist())

    def operating_points(self):
        """The scout's, with the twin network's dissipation in closed form: sum_ij 2 |w_ij| (x_i - s_ij y_j)^2 =
        2 [x^2 . (|W| 1) + (1^T |W|) . y^2 - 2 x^T W y] per row (identical to the (B, N_v, N_h) sum, tested)."""
        if self.is_rbm:
            return super().operating_points()
        m = self.model; x = self.X[self.op_idx]
        gen = torch.Generator(device=self.device).manual_seed(31 + self.seed)
        sig_h = m.half / math.sqrt(m.cfg.beta_paper * m.cfg.n_v); sig_v = m.half / math.sqrt(m.cfg.beta_paper * m.cfg.n_h)
        zh = m.relax_y(x); yb = m.binarize(zh, m.cfg.n_v, gen); zv = m.relax_x(yb)
        normal = torch.distributions.Normal(0.0, 1.0)
        rec = normal.cdf((zv * torch.sign(x)) / sig_v).clamp_min(1e-12).log().mean()
        wa = m.W.abs()
        P = 2 * ((x * x) @ wa.sum(1) + (yb * yb) @ wa.sum(0) - 2 * ((x @ m.W) * yb).sum(1))
        sa, sb = m.sgn(m.a), m.sgn(m.b)
        P = P + (2 * m.a.abs()[None] * (x - (sa * m.half)[None]) ** 2).sum(1) + (2 * m.b.abs()[None] * (yb - (sb * m.half)[None]) ** 2).sum(1)
        P = P + 2 * m.cfg.g_leak * ((x * x).sum(1) + (yb * yb).sum(1))
        return dict(z_h_abs_mean=float(zh.abs().mean()), z_h_over_sigma_median=float((zh.abs() / sig_h).median()), z_h_abs_q10_V=float(zh.abs().quantile(0.1)),
                    z_h_abs_q50_V=float(zh.abs().median()), z_v_abs_q50_V=float(zv.abs().median()), z_v_over_sigma_median=float((zv.abs() / sig_v).median()),
                    sigma_t_h_V=sig_h, sigma_t_v_V=sig_v, recon_loglik_per_spin=float(rec), p_net_W=float(P.mean()),
                    p_net_pair_mean_W=float(P.mean() / (m.cfg.n_v * m.cfg.n_h)), w_abs_mean_S=float(wa.mean()), M_h_mean_S=float((wa.sum(0) + m.b.abs()).mean()))

    def checkpoint(self, step):
        """The scout's checkpoint (one SVD) with the hidden-layer columns added at the chi checkpoints."""
        W = self.model.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W)
        kk = min(K_MODES + 2, len(Sv))
        al = rkm.alignment(U, self.modes, kk)
        row = dict(step=step, t=time.time() - self.t0)
        for i in range(N_TRACK):
            row[f"sv{i + 1}"] = float(Sv[i]) if i < len(Sv) else float("nan")
        row["sv_median"] = float(np.median(Sv)); row["w_rms"] = float(W.std()); row["w_absmax"] = float(np.abs(W).max())
        row["live_edge"] = row["sv_median"] * self.bulk["top_over_median"]
        a_vec = self.model.a.detach().cpu().numpy(); mean_dir = self.modes[:, 0]
        row["bias_norm"] = float(np.linalg.norm(a_vec)); row["bias_align_mean"] = float(abs(a_vec @ mean_dir) / max(np.linalg.norm(a_vec), 1e-30))
        weff = C.effective_coupling(self.model, U, kk, self.is_rbm, self.setting["beta_paper"])
        for i in range(kk):
            row[f"best_mode_u{i + 1}"] = int(np.argmax(al[i])); row[f"align_u{i + 1}"] = float(al[i].max()); row[f"weff_u{i + 1}"] = weff[i]
        for b in range(K_MODES + 1):
            col = al[:, b]; j = int(np.argmax(col))
            row[f"mode{b}_sv_index"] = j; row[f"mode{b}_align"] = float(col.max()); row[f"mode{b}_sv"] = float(Sv[j]); row[f"mode{b}_weff"] = weff[j]
        if self.chi_due(step):
            t_chi = time.time()
            res = self.chi_and_tau(U, kk, V=Vt.T)
            for i in range(kk):
                for key in ("chi", "tau", "mabs", "binder", "mmean", "m2", "m4", "chiabs"):
                    row[f"{key}_u{i + 1}"] = res[key][i]
                    row[f"{key}h_u{i + 1}"] = res["hidden"][key][i]
                if "cross" in res:
                    for key in ("cvh", "cvhabs", "corrvh"):
                        row[f"{key}_u{i + 1}"] = res["cross"][key][i]
            row["t_chi"] = time.time() - t_chi
            row.update(self.operating_points())
        self.metrics.append(row); self.svals.append(Sv.copy()); self.vecs.append(U[:, :kk].copy())
        return row


    def train(self):
        """The scout's loop with one change (amendment 5): a checkpoint is taken whenever chi is due, not only at multiples of `every`
        (the scout's loop checkpoints at multiples of `every` = 25 only, so a dense chi cadence of 10 was realized as 50)."""
        self.t0 = time.time()
        log(self.dir, f"start {self.id} N {self.N:.1f} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device}")
        r = self.checkpoint(0); log(self.dir, f"step 0 sv1 {r['sv1']:.4g} bulk99 {self.bulk['q99']:.4g} weff1 {r['weff_u1']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g}")
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.every == 0 or step == self.steps or self.chi_due(step):
                r = self.checkpoint(step)
                if step % 1000 == 0 or step == self.steps:
                    log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} {r['sv3']:.4g} med {r['sv_median']:.4g} align {r['align_u1']:.2f} {r['align_u2']:.2f} {r['align_u3']:.2f} "
                                  f"weff1 {r['mode1_weff']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g} tau1 {r.get('tau_u1', float('nan')):.3g} {time.time() - self.t0:.0f}s")
                    self.save()
        self.save()
        log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")


def make_run(dataset, arm, nh, seed, steps=None, tag="", every=None, setting=None, device="cpu"):
    S = setting or run_setting(dataset, nh, arm=arm, tag=tag)
    return Run(dataset, arm, nh, seed, device, S, get_rates(), steps=steps, tag=tag, every=every)


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    """The new datasets' spectra (the scout's report format) plus the planted modes' strength relative to the bulk and against N_v."""
    rep = {}
    for name in list(NEW_DATASETS) + ["mnist14"]:
        D = C.get_data(name); S = D["spins"]; n_v = S.shape[1]
        mean_dir = D["mean"] / np.linalg.norm(D["mean"]); ce = D["cov_eig"]
        row = dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(S.mean(0)).mean()),
                   cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)), cov_eig_bulk_k=float(ce[K_MODES]),
                   gap_over_bulk=[float((ce[i] - ce[i + 1]) / ce[K_MODES]) for i in range(K_MODES)],
                   eig_over_nv=[float(ce[i] / n_v) for i in range(K_MODES)],
                   mean_vs_cov_modes=np.abs(mean_dir @ D["cov_modes"][:, :K_MODES + 1]).tolist(),
                   chi_data_nv=[float(mean_dir @ np.cov(S.T) @ mean_dir)] + [float(ce[b]) for b in range(K_MODES)])
        if "xi" in D:
            al = np.abs(D["cov_modes"][:, :K_MODES + 1].T @ D["xi"].T / math.sqrt(n_v))
            row["align_cov_modes_vs_planted"] = al.tolist(); row["c"] = D["c"].tolist()
        if "labels" in D:
            row["label_counts"] = np.bincount(D["labels"]).tolist(); row["threshold"] = C.MNIST_THRESHOLD
        rep[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k not in ("align_cov_modes_vs_planted", "mean_vs_cov_modes")}))
    scout = jload(SCOUT_ROOT / "data" / "data_report.json") if (SCOUT_ROOT / "data" / "data_report.json").exists() else {}
    if "mnist14" in scout and "mnist14" in rep:
        rep["_check"] = dict(mnist14_top_eig_scout=scout["mnist14"]["cov_eig_top8"][:3], mnist14_top_eig_here=rep["mnist14"]["cov_eig_top8"][:3])
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    """Per dataset and arm at the ladder's size: the cost of one update, one SVD checkpoint and one chi checkpoint (one thread), and the
    cost of a full row under the scout's cadence and under the dense pilot cadence."""
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for name in a.datasets:
        for nh in SIZES[name]:
            for arm in a.arms:
                S = dict(run_setting(name, nh, arm=arm)); S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
                t = time.time(); r = Run(name, arm, nh, 0, "cpu", S, get_rates(), steps=100, tag="bench", every=10 ** 9); t_init = time.time() - t
                r.t0 = time.time()
                t = time.time()
                for _ in range(a.n_upd):
                    r.update()
                t_upd = (time.time() - t) / a.n_upd
                W = r.model.W.detach().cpu().numpy(); t = time.time(); U, Sv, Vt = rkm.svd_np(W); t_svd = time.time() - t
                t = time.time(); r.checkpoint(0); t_ckpt = time.time() - t
                kk = min(K_MODES + 2, len(Sv)); t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
                t = time.time(); r.operating_points(); t_ops = time.time() - t
                n_ckpt = 20000 // 25; n_chi_scout = 60 + 30 + 68; t_svd_ckpt = t_ckpt - t_chi - t_ops      # the checkpoint at step 0 carries a chi evaluation
                row = dict(n_v=r.n_v, nh=nh, N=r.N, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_checkpoint_s=t_ckpt, t_svd_checkpoint_s=t_svd_ckpt, t_chi_s=t_chi, t_ops_s=t_ops,
                           est_row_h_20000_scout_cadence=(20000 * t_upd + n_ckpt * t_svd_ckpt + n_chi_scout * (t_chi + t_ops)) / 3600,
                           est_pilot_h_2000_dense10=(PILOT_STEPS * t_upd + (PILOT_STEPS // 10) * (t_svd_ckpt + t_chi + t_ops)) / 3600)
                out[f"{name}_{arm}_nh{nh}"] = row
                print(name, arm, nh, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
                jdump(out, ROOT / "bench.json")


def cmd_pilot(a):
    """Part 1: one arm of one dataset at the ladder's size, seed 0, PILOT_STEPS updates, the SVD every 10 and chi at every checkpoint;
    records the departures, the chi series through the first transition and the schedule it implies (schedule_from_pilot)."""
    nh = a.nh or SIZES[a.dataset][-1 if a.dataset != "mnist14" else 0]
    S = dict(run_setting(a.dataset, nh, arm=a.arm)); S["chi_schedule"] = [(a.steps, 10)]; S["chi_every"] = 10
    r = Run(a.dataset, a.arm, nh, 0, "cpu", S, get_rates(), steps=a.steps, tag="pilot", every=10)
    r.train()
    dep = base.pilot_departures(r)
    M = {k: np.array([m.get(k, np.nan) for m in r.metrics]) for k in r.metrics[-1]}
    cu = C.u_curve(M, 1, r.n_v); pk = C.peak_stats(cu)
    n_rise = int(((cu["chi"] > cu["chi"][0] * 1.15) & (cu["step"] <= (pk["step_at_peak"] if pk else a.steps))).sum()) if pk else 0
    rec = dict(dataset=a.dataset, arm=a.arm, nh=nh, N=r.N, steps=a.steps, rate=r.rate, departures=dep, weff_u1_end=float(M["weff_u1"][-1]), weff_mode1_end=float(M["mode1_weff"][-1]),
               sv1_end=float(M["sv1"][-1]), align_end=[float(M[f"mode{b}_align"][-1]) for b in range(5)], chi_u1_peak=pk, n_chi_points_in_rise_u1=n_rise,
               seconds=float(M["t"][-1]), implied=schedule_from_pilot(dep, a.steps))
    p = ROOT / "pilots" / f"{a.dataset}_{a.arm}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    """Combine the pilots into pilots/schedule.json: per dataset AND arm (amendment 1: the circuit's cascade runs later in updates than the
    RBM's at the declared rates, so each arm's pilot sets its own dense window and budget by schedule_from_pilot)."""
    out = {}
    for p in sorted((ROOT / "pilots").glob("*_*.json")):
        r = jload(p)
        if "departures" not in r:
            continue
        sch = schedule_from_pilot(r["departures"], r.get("steps", PILOT_STEPS))
        sch["n_chi_points_in_rise_u1"] = r.get("n_chi_points_in_rise_u1"); sch["pilot"] = p.name
        out[f"{r['dataset']}_{r['arm']}"] = sch
        print(f"{r['dataset']}_{r['arm']}", json.dumps(sch))
    jdump(out, schedule_path())


def cmd_declare(a):
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-bachtis", base="the collapse scout's declaration results/e4_rkm_collapse/declared.json for every clause not restated here (construction, observables, the collapse measure)",
        setting=SETTING, new_datasets=NEW_DATASETS, sizes=SIZES, rates=get_rates(), rate_factor=RATE_FACTOR,
        data=dict(planted="the collapse scout's generator (rkm.PlantedData) at N_v 500, 1000, 2000 with the SAME four planted modes c = (0.6, 0.5, 0.35, 0.25) and noise 0.6 (10000 rows, seed 0): the planted strengths are HELD FIXED per pixel, so the covariance eigenvalue of each planted mode grows in proportion to N_v (the per-pixel statistics are planted20's and planted80's; this is the scaling of an image's coherent modes with its resolution, and the data's cluster level N_v chi_1 = lambda_1 grows with N_v, which is what the scout's bounded-peak reading must be tested against); the spectra per set in data/data_report.json",
                  mnist28="binarized MNIST 28x28 (N_v 784) from the programme's loader (pool 1, pixels / 255, threshold 0.5, the class-balanced 600 per class draw of the training pool with numpy default_rng(4242), the scout's rule); the mnist14 set is rebuilt by the scout's rule and checked against its spectrum"),
        models="the scout's binarized Kirchhoff machine and +-1 RBM control (clln_edges/rkm.py TwinRKM form binarized, linear law, beta 0.1, PCD-1 product rule, minibatch 64, init N(0, 1e-3 S), v0 1 V, leak 1e-4 S; BinaryRBM PCD-1) at N_h = N_v on the planted ladder (N 500, 1000, 2000) and on mnist28 (N_h 784), 3 seeds each; Part 4: mnist14 at N_h 640 and 2560 (the scout's two under-resolved rows) at the new rate",
        init=dict(circuit="the scout's N(0, 1e-3 S): its init bulk w_eff is scale-free, sqrt(beta) (1 + sqrt(N_h / N_v)) = 0.632 at N_h = N_v on every size",
                  rbm=f"sigma0 = {BULK_WEFF_INIT:.3f} / (sqrt(N_v) + sqrt(N_h)) so the RBM's init bulk singular value equals the circuit's init bulk w_eff (0.0141 at N 500, 0.0100 at 1000, 0.00707 at 2000, 0.0113 at mnist28; the scout's fixed 0.01 at N 1000 within 1 percent and at mnist14 N_h 2560 within 2 percent); at the scout's fixed 0.01 the RBM at N 2000 would start with its bulk edge at 0.89, inside the critical region; the Part 4 mnist14 rows keep the scout's 0.01 (only their rate changes)"),
        rate=dict(rule=f"{RATE_FACTOR} x the scout's sized rates on every dataset (paper {RATE_FACTOR * C.SCOUT_RATES['paper']:.4g} S per unit contrast, rbm {RATE_FACTOR * C.SCOUT_RATES['rbm_pcd']:.4g})",
                  contingency="if a pilot puts the first departure (the mean or data mode 1) under 100 updates the dataset's rate is lowered another 3x and the pilot repeated, recorded in rates.json and as an amendment before any row of that dataset"),
        pilot=dict(rows="one row per dataset and arm at the ladder's size (planted500 / 1000 / 2000 at N_h = N_v, mnist28 at 784, mnist14 at 640), seed 0, 2000 updates, the SVD and chi at every 10 updates",
                   sets="the dense chi window and the budget per dataset by schedule_from_pilot: chi every 10 updates until 2x the first covariance mode's departure (at least 500 updates), every 25 to 2x that, every 50 to 2x that again, then every 250 (the scout's tail cadence); the budget 3x the last departed mode's step (at least 5000, rounded up to 1000) when all four modes departed within the pilot, else the scout's 20000 (planted) / 30000 (mnist); the two arms' pilots combined by the earlier first-covariance departure and the later last departure",
                   resolved="the first transition counts as resolved when the chi series along u1 has at least 5 points between the base and the peak"),
        observables=dict(scout="the scout's at every checkpoint (every 25 updates: the SVD, alignments, w_eff of every tracked direction; at the chi checkpoints 300 sweeps of 128 persistent chains: chi, chiabs, mabs, Binder, tau along u1..u6, the comparator operating points, the reconstruction proxy, the dissipation)",
                         hidden="NEW: the hidden-layer magnetization m^h_alpha = (y / (v0/2)) . v_alpha / N_h along the right singular vector v_alpha paired with each tracked u_alpha, from the same chains (y the hidden sample of each sweep): chih = N_h var(m^h) (times N_h in the analysis: the paramagnet at 1, Bachtis's normalization), the connected chiabsh = N_h (<m^2> - <|m|>^2), mabsh, binderh and the sampler's tauh; columns `<key>h_u<i>`",
                         dissipation="the twin network's 2 sum |w| d^2 in closed form (the same number as the scout's elementwise sum, tested)"),
        collapse="exactly the scout's (e4_rkm_collapse.collapse_group: the Bhattacharjee-Seno measure with the overlap floor, the mean-field fit a = b = 1/2 with w_c free, the free fit in the physical box a in [0, 1.5], b in [0, 1], the null, 50 bootstrap draws over seeds) on (i) the planted ladder N 500, 1000, 2000 alone, (ii) the pooled planted family with the scout's planted20 and planted80 rows (N 14 to 2000), (iii) the pooled mnist family with the scout's mnist7 and mnist14 rows plus mnist28 (N 22 to 784), the scout's two under-resolved mnist14 rows (N_h 640, 2560) replaced by the Part 4 re-runs where they exist; per direction (u1, data mode 1), per quantity (chi, chiabs, chih, chiabsh, tau); the size dependence of the u1 peak (visible and hidden), the half-rise w_eff and the tau peak against N from 14 to 2000, each new size's peak against its data's own cluster level lambda_1",
        predictions=dict(bachtis="the peak along u1 grows with b near 1/2 and the mean-field collapse beats the null by 2x or more with w_c 0.9 to 1.2 on the ladder N 500 to 2000; the hidden chih peaks at the same w_eff with the same exponent",
                         scout="b stays below 0.1 (bootstrap 16 to 84 inside [0, 0.15]), the mean-field rescaling no better than the null within a factor 1.5, the peak bounded by the visible layer's own cluster level lambda_1 (N_v chi peak at most about lambda_1 of the data on the planted sets, growing with N_v because lambda_1 does, not because N does), the half-rise w_eff within 0.8 to 1.3 converging toward 1; the hidden susceptibility peaks at the same coupling and adds no growth the visible one hides",
                         control="the RBM control shows the circuit's exponents either way (the scout's identity: the binarized circuit's product rule is an RBM's PCD rule)",
                         cost="a planted2000 circuit row 3 to 4 h on one thread (SVD 5.6 s at 2000 x 2000, a chi checkpoint about 20 s, an update about 0.1 s: results/e4_rkm_bachtis/bench.json), the RBM row a third of that"),
        budget=dict(hours=48, lanes="six single-thread lanes on logical cores 12, 13, 14, 15, 30, 31 (coordinator 2026-10-24T22:53Z: the effort 2 training moved its threads off 12 and 13), the ngspice release replica's pace read every 2 h and two lanes SIGSTOPped above 9.3 s per sample",
                    parts=["1 the pilots (10 rows: 5 datasets x 2 arms, about 1.5 h at N 2000)", "2 the planted ladder (18 rows; planted2000 seed 0 first)", "3 mnist28 at N_h 784 (6 rows)", "4 mnist14 N_h 640 and 2560 at the new rate (12 rows) if the budget allows", "5 the reading"],
                    cut_order=["Part 4 mnist14 N_h 2560 (then 640)", "the third seed of the planted2000 RBM rows", "the third seed of planted1000"],
                    cut_by_lanes="six lanes hold every declared row (about 40 lane-hours of rows over 48 h); if the replica pace rule stops two lanes for long, Part 4 is the first cut; Part 4 runs after Parts 2 and 3 complete"),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


def cmd_run(a):
    r = make_run(a.dataset, a.arm, a.nh, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    rows = []
    for name in a.datasets:
        for nh in SIZES[name]:
            for s in SETTING["seeds"]:
                for arm in ARMS:
                    rows.append(f"{name} {arm} {nh} {s}")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def runs_in(root, exclude_tags=("pilot", "bench", "smoke")):
    out = {}
    for p in sorted((root / "runs").glob("*/metrics.csv")):
        d = p.parent
        if any(t in d.name for t in exclude_tags) or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out[d.name] = d
    return out


def all_runs():
    """This task's finished rows plus the scout's tracked rows; a scout row is dropped where this task re-ran the same (dataset, arm, nh) (Part 4)."""
    mine = runs_in(ROOT); scout = runs_in(SCOUT_ROOT)
    redone = {tuple(k.split("_s")[0].rsplit("_", 1)) for k in mine}
    out = {k: dict(dir=d, source="bachtis") for k, d in mine.items()}
    for k, d in scout.items():
        if tuple(k.split("_s")[0].rsplit("_", 1)) in redone:
            continue
        out[k] = dict(dir=d, source="scout")
    return out


def first_window(chi, best_mode, first_mode, hold=3, rise=3.0, fall=0.5):
    """The first transition's window on a chi series along u1: starts where u1's best data mode equals `first_mode` for `hold` consecutive
    chi checkpoints, ends at the first checkpoint where chi has fallen below `fall` times its running maximum after that maximum exceeded
    `rise` times the base (the median of the first five values), or where u1 leaves the mode. Boolean mask."""
    n = chi.size; inside = np.zeros(n, dtype=bool)
    if n < hold + 2:
        return inside
    start = None
    for t in range(n - hold + 1):
        if all(best_mode[t:t + hold] == first_mode):
            start = t; break
    if start is None:
        return inside
    base = float(np.nanmedian(chi[:5])); run_max = -np.inf
    for t in range(start, n):
        if best_mode[t] != first_mode:
            break
        if run_max > rise * base and chi[t] < fall * run_max:
            break
        inside[t] = True
        run_max = max(run_max, chi[t])
    return inside


def curves_of(M, cfg, cfg_dep=None):
    """The scout's curves along the data modes and the model's own directions, with the hidden-layer quantities when the row carries them;
    cfg_dep the departure steps per data mode (`base.departures`) for the first-transition window (the mode that departs first)."""
    n_v, n_h = cfg["n_v"], cfg["nh"]
    cur = {b: C.mode_curve(M, b, n_v) for b in range(K_MODES + 1)}
    cur.update({f"u{i}": C.u_curve(M, i, n_v) for i in (1, 2, 3)})
    # the FIRST transition along the model's top direction (`first_window`): from the point where u1 aligns with the mode that departs
    # first (the mean on every set here) to the first collapse of chi after its first prominent peak; beyond it u1 turns toward the
    # cluster modes and chi carries their hopping term (on the planted sets the late u1 values are the cluster level, not the ordering
    # of the mean). Keys `<q>_first` on u1, NaN outside.
    first_mode = int(np.nanargmin([cfg_dep.get(b, np.inf) for b in range(K_MODES + 1)])) if cfg_dep else 0
    inside = first_window(cur["u1"]["chi"], cur["u1"]["best_mode"], first_mode)
    for key in ("chi", "chiabs", "tau"):
        y = cur["u1"][key].copy(); y[~inside] = np.nan; cur["u1"][f"{key}_first"] = y
    cur["u1"]["first_mode"] = int(first_mode); cur["u1"]["n_first"] = int(inside.sum())
    if "chih_u1" in M:
        for b in range(K_MODES + 1):
            fin = np.isfinite(base.mode_series(M, b, "chi"))
            for key in ("chih", "chiabsh", "tauh", "mabsh", "binderh"):
                s = base.mode_series(M, b, key)[fin]
                cur[b][key] = s * n_h if key in ("chih", "chiabsh") else s
        for i in (1, 2, 3):
            fin = np.isfinite(M[f"chi_u{i}"])
            for key in ("chih", "chiabsh", "tauh", "mabsh", "binderh"):
                s = M[f"{key}_u{i}"][fin]
                cur[f"u{i}"][key] = s * n_h if key in ("chih", "chiabsh") else s
        for key in ("chih", "chiabsh", "tauh"):
            y = cur["u1"][key].copy(); y[~inside] = np.nan; cur["u1"][f"{key}_first"] = y
    return cur


def peak_first(curve):
    """The first transition's peak along u1: chi, the hidden chih, chiabs and tau inside the window (`curves_of`), with the w_eff at the
    peak and the half-rise, the number of chi points in the rise (base to peak) and the window's length."""
    if "chi_first" not in curve:
        return None
    y = curve["chi_first"]; w = curve["w"]; fin = np.isfinite(y)
    if fin.sum() < 3:
        return None
    i = int(np.nanargmax(y)); b0 = float(y[fin][0]); pk = float(y[i]); j = np.where(y > 0.5 * (b0 + pk))[0]
    rise = int(((y > 1.15 * b0) & (np.arange(y.size) <= i)).sum())
    out = dict(chi_base=b0, chi_peak=pk, w_at_peak=float(w[i]), step_at_peak=int(curve["step"][i]), w_half=float(w[j[0]]) if j.size else None, n_points_in_rise=rise,
               n_window=int(curve["n_first"]), first_mode=int(curve["first_mode"]), tau_peak=float(np.nanmax(curve["tau_first"])), chiabs_peak=float(np.nanmax(curve["chiabs_first"])),
               ratio_peak_over_base=pk / max(b0, 1e-30))
    if "chih_first" in curve:
        yh = curve["chih_first"]; ih = int(np.nanargmax(yh))
        out.update(chih_peak=float(yh[ih]), w_at_chih_peak=float(w[ih]), step_at_chih_peak=int(curve["step"][ih]), tauh_peak=float(np.nanmax(curve["tauh_first"])))
    return out


def peak_h(curve):
    """The hidden chi peak along the curve's direction (height, w_eff, half-rise), when tracked."""
    if "chih" not in curve or curve["chih"].size < 3:
        return None
    y = curve["chih"]; w = curve["w"]; i = int(np.nanargmax(y)); b0 = float(y[0]); pk = float(y[i]); j = np.where(y > 0.5 * (b0 + pk))[0]
    ya = curve["chiabsh"]; ia = int(np.nanargmax(ya))
    return dict(chih_base=b0, chih_peak=pk, w_at_chih_peak=float(w[i]), w_half_h=float(w[j[0]]) if j.size else None, chih_end=float(y[-1]),
                tauh_peak=float(np.nanmax(curve["tauh"])), chiabsh_peak=float(ya[ia]), w_at_chiabsh_peak=float(w[ia]), mabsh_end=float(curve["mabsh"][-1]))


FAMILIES = {"planted_ladder": ("planted500", "planted1000", "planted2000"), "planted_all": ("planted20", "planted80", "planted500", "planted1000", "planted2000"),
            "mnist_all": ("mnist7", "mnist14", "mnist28")}
QUANTITIES = ("chi", "chiabs", "chih", "chiabsh", "tau")
QUANTITIES_FIRST = ("chi_first", "chiabs_first", "chih_first", "chiabsh_first", "tau_first")     # u1 inside the first transition's window


def nv_nh_fit(pts):
    """The two-parameter size law chi_peak = C N_v^alpha N_h^beta by least squares in the logs over (n_v, n_h, chi_peak) points (at least
    four), with the standard errors of alpha and beta from the residual variance (the analysis's fit, factored out unchanged at the landing
    so it can be tested on planted exponents); Bachtis's N = sqrt(N_v N_h) with b = 1/2 is alpha = beta = 1/4."""
    if len(pts) < 4:
        return None
    A = np.array([[math.log(nv), math.log(nh), 1.0] for nv, nh, _ in pts]); y = np.array([math.log(c) for _, _, c in pts])
    coef, res_, *_ = np.linalg.lstsq(A, y, rcond=None)
    pred = A @ coef; resid = y - pred; dof = max(len(pts) - 3, 1); s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    return dict(alpha_nv=float(coef[0]), beta_nh=float(coef[1]), se_alpha=float(math.sqrt(cov[0, 0])), se_beta=float(math.sqrt(cov[1, 1])), n=len(pts), rms_log_resid=float(math.sqrt(s2)))


def cmd_analyze(a):
    runs = all_runs(); res = {}
    data_rep = jload(ROOT / "data" / "data_report.json") if (ROOT / "data" / "data_report.json").exists() else {}
    scout_rep = jload(SCOUT_ROOT / "data" / "data_report.json") if (SCOUT_ROOT / "data" / "data_report.json").exists() else {}
    for name, it in runs.items():
        M, cfg = C.load_run(it["dir"])
        dep = base.departures(M, cfg)
        order = sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])
        cur = curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
        ds = cfg["dataset"]
        lam1 = (data_rep.get(ds, {}).get("chi_data_nv") or [None, None])[1] if ds in data_rep else ((scout_rep.get(ds, {}).get("chi_data") or [None, None])[1] * cfg["n_v"] if ds in scout_rep else None)
        ops = {k: float(M[k][np.isfinite(M[k])][-1]) for k in ("p_net_W", "recon_loglik_per_spin", "z_h_abs_q50_V", "sigma_t_h_V", "M_h_mean_S") if k in M and np.isfinite(M[k]).any()}
        res[name] = dict(dataset=ds, arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], source=it["source"], steps=int(M["step"][-1]), rate=cfg["rate"],
                         departures=dep, order=[b for _, b in order], n_departed=len(order), lambda1_data=lam1,
                         peaks={str(b): C.peak_stats(cur[b]) for b in list(range(K_MODES + 1)) + ["u1", "u2", "u3"]},
                         peaks_h={str(b): peak_h(cur[b]) for b in (1, "u1", "u2")}, peak_first=peak_first(cur["u1"]), ops_end=ops, seconds=float(M["t"][-1]), n_chi_points=int(np.isfinite(M["chi_u1"]).sum()), _curves=cur)
    # the pilots (seed 0, 2000 updates, chi every 10 throughout): extra realizations of the first transition under another sampling
    # stream (amendment 4), in the first-transition table and the size figure only, never in the collapse fits
    pil = {}
    for p in sorted((ROOT / "runs").glob("*_pilot/metrics.csv")):
        d = p.parent
        if "done" not in open(d / "log.txt").read():
            continue
        M, cfg = C.load_run(d); dep = base.departures(M, cfg)
        cur = curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
        pil[d.name] = dict(dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], source="pilot", steps=int(M["step"][-1]), rate=cfg["rate"],
                           peak_first=peak_first(cur["u1"]), departures={b: v["step"] for b, v in dep.items()})
    jdump(pil, ROOT / "analysis_pilots.json")
    jdump({k: {kk: vv for kk, vv in v.items() if kk != "_curves"} for k, v in res.items()}, ROOT / "analysis.json")
    # the first-transition peak against N: per (dataset, arm, N_h) the realizations (rows and pilots), and log-log slopes along the
    # N_h = N_v diagonal (planted sets at N_h = N_v, mnist at N_h within 0.8 to 1 of N_v) and within each dataset (fixed N_v, N_h varied)
    first_tab = {}
    for k, v in list(res.items()) + list(pil.items()):
        pf = v.get("peak_first")
        if not pf:
            continue
        e = first_tab.setdefault(f"{v['dataset']}_{v['arm']}_nh{v['nh']}", dict(dataset=v["dataset"], arm=v["arm"], nh=v["nh"], n_v=v["n_v"], N=v["N"], rows=[], pilots=[], ft=[]))
        bucket = "pilots" if v["source"] == "pilot" else ("ft" if k.endswith("_ft") else "rows")     # amendment 5: ft rows and pilots carry the dense cadence
        e[bucket].append(dict(seed=v["seed"], chi_peak=pf["chi_peak"], w_at_peak=pf["w_at_peak"], w_half=pf["w_half"], n_points_in_rise=pf["n_points_in_rise"],
                              chih_peak=pf.get("chih_peak"), tau_peak=pf["tau_peak"], chiabs_peak=pf["chiabs_peak"], step_at_peak=pf["step_at_peak"],
                              w_width=(pf["w_at_peak"] - pf["w_half"]) if pf["w_half"] is not None else None))
    for e in first_tab.values():
        pk = [r["chi_peak"] for r in e["rows"]]; res_ = [r["chi_peak"] for r in e["ft"] + e["pilots"]]; pka = pk + res_
        e["gmean_rows"] = float(np.exp(np.mean(np.log(pk)))) if pk else None; e["gmean_all"] = float(np.exp(np.mean(np.log(pka)))) if pka else None
        # the resolved realizations (ft rows and pilots at the dense cadence) for the scout's rows (cadence 25) the rows themselves
        e["gmean_resolved"] = float(np.exp(np.mean(np.log(res_)))) if res_ else (e["gmean_rows"] if e["dataset"] in ("planted20", "planted80", "mnist7", "mnist14") and e["nh"] <= 160 else None)
        e["n_resolved"] = len(res_) if res_ else (len(pk) if e["gmean_resolved"] else 0)
        e["min_points_in_rise"] = min([r["n_points_in_rise"] for r in e["rows"] + e["pilots"] + e["ft"]] or [0])
        for q in ("w_width", "tau_peak", "chiabs_peak", "chih_peak", "w_at_peak"):
            vals = [r[q] for r in e["ft"] + e["pilots"] if r.get(q)]
            e[f"{q}_resolved_mean"] = float(np.mean(vals)) if vals else None
    def slope(points):
        pts = [(math.log(N), math.log(y)) for N, y in points if y and N]
        if len(pts) < 2:
            return None
        x = np.array([p[0] for p in pts]); y = np.array([p[1] for p in pts]); A = np.vstack([x, np.ones_like(x)]).T
        b, c = np.linalg.lstsq(A, y, rcond=None)[0]; return dict(slope=float(b), n=len(pts), N_range=[float(math.exp(x.min())), float(math.exp(x.max()))])
    slopes = {}
    for arm in ARMS:
        diag = [(e["N"], e["gmean_resolved"]) for e in first_tab.values() if e["arm"] == arm and e["gmean_resolved"] and (0.8 <= e["nh"] / e["n_v"] <= 1.25)]
        slopes[f"diagonal_resolved_{arm}"] = slope(diag)
        diag_l = [(e["N"], e["gmean_resolved"]) for e in first_tab.values() if e["arm"] == arm and e["gmean_resolved"] and e["N"] >= 400]
        slopes[f"ladder_resolved_{arm}"] = slope(diag_l)
        diag_all = [(e["N"], e["gmean_all"]) for e in first_tab.values() if e["arm"] == arm and e["gmean_all"] and (0.8 <= e["nh"] / e["n_v"] <= 1.25)]
        slopes[f"diagonal_all_realizations_{arm}"] = slope(diag_all)
        # the rise's width in w_eff (peak minus half-rise), the sampler's tau at the peak, the connected and the hidden peaks on the ladder's
        # dense realizations: their own size exponents (the width's is minus the collapse's a)
        for q in ("w_width", "tau_peak", "chiabs_peak", "chih_peak"):
            pts = [(e["N"], e[f"{q}_resolved_mean"]) for e in first_tab.values() if e["arm"] == arm and e.get(f"{q}_resolved_mean") and e["N"] >= 400]
            slopes[f"ladder_{q}_{arm}"] = slope(pts)
        for ds in ("planted20", "planted80", "mnist7", "mnist14"):
            pts = [(e["N"], e["gmean_rows"]) for e in first_tab.values() if e["arm"] == arm and e["dataset"] == ds and e["gmean_rows"] and e["min_points_in_rise"] >= 3]
            slopes[f"fixed_nv_{ds}_{arm}"] = slope(pts)
    # the two-parameter law chi_peak = C N_v^alpha N_h^beta over every resolved realization (the scout's rows at cadence 25 with at least
    # 3 points in the rise, the ft rows and the pilots): Bachtis's N = sqrt(N_v N_h) with b = 1/2 is alpha = beta = 1/4; the diagonal
    # alone cannot separate alpha from beta
    for arm in ARMS:
        pts = []
        for e in first_tab.values():
            if e["arm"] != arm:
                continue
            for r in e["ft"] + e["pilots"]:
                pts.append((e["n_v"], e["nh"], r["chi_peak"]))
            if e["dataset"] in ("planted20", "planted80", "mnist7", "mnist14"):
                for r in e["rows"]:
                    if r["n_points_in_rise"] >= 3:
                        pts.append((e["n_v"], e["nh"], r["chi_peak"]))
        fit = nv_nh_fit(pts)
        if fit:
            slopes[f"nv_nh_fit_{arm}"] = fit
    jdump(dict(table=first_tab, slopes=slopes, note="first-transition chi peak along u1 (N_v normalization, paramagnet 1); gmean over realizations; rows with under 3 chi points in the rise excluded from the row slopes"), ROOT / "first_transition.json")
    for k, v in slopes.items():
        print("slope", k, v)
    coll = {}
    def fit_group(label, vs, b, key):
        meta = [dict(N=v["N"], nh=v["nh"], seed=v["seed"], curve=v["_curves"][b]) for v in vs if key in v["_curves"][b]]
        if len({round(m["N"], 1) for m in meta}) < 2:
            return
        r = C.collapse_group(meta, key=key, b_mode=b, boot=a.boot)
        if r:
            coll[f"{label}_mode{b}_{key}"] = dict(group=label, mode=b, key=key, **r)
            print(label, "mode", b, key, "null", f"{r['null']['quality_raw']:.4f} (ov {r['null']['overlap']:.2f})", "mf", f"{r['mf']['quality_raw']:.4f} wc {r['mf']['wc']:.3f}", "free",
                  f"a {r['free']['a']:.2f} b {r['free']['b']:.2f} wc {r['free']['wc']:.3f} q {r['free']['quality_raw']:.4f}", "mf/null", f"{r['mf_over_null_raw']:.2f}",
                  "boot b", f"{r.get('boot_b', {}).get('q16', float('nan')):.2f} to {r.get('boot_b', {}).get('q84', float('nan')):.2f}", flush=True)
    for fname, members in FAMILIES.items():
        for arm in ARMS:
            vs = [v for v in res.values() if v["dataset"] in members and v["arm"] == arm]
            if len({v["dataset"] for v in vs}) < 2:
                continue
            for b in (1, "u1"):
                for key in QUANTITIES:
                    fit_group(f"{fname}_{arm}", vs, b, key)
            for key in QUANTITIES_FIRST:
                fit_group(f"{fname}_{arm}", vs, "u1", key)
    # the per-dataset fits where a dataset has two sizes (mnist14 with the Part 4 rows and the scout's small ones)
    for ds in ("mnist14",):
        for arm in ARMS:
            vs = [v for v in res.values() if v["dataset"] == ds and v["arm"] == arm]
            if len({v["nh"] for v in vs}) >= 2:
                for b in (1, "u1"):
                    for key in ("chi", "chiabs", "tau"):
                        fit_group(f"{ds}_{arm}", vs, b, key)
    jdump(coll, ROOT / "collapse.json")
    # tables
    lines = ["# Finite size (analysis.json): mean over seeds; N_v chi normalized to the paramagnet at 1; lambda_1 the data's own cluster level along covariance mode 1", "",
             "| dataset | arm | N_h | N | seeds | source | rate | departed (of 5) | t_dep m / 1 / 2 / 3 | N_v chi peak u1 / mode 1 (whole run) | lambda_1 (data) | FIRST transition: N_v chi peak u1 | w_eff at it | half-rise | points in rise | N_h chi^h peak | tau peak (vis / hid) | chiabs peak | N_h chi^h peak u1 / mode 1 (whole run) | w_eff half-rise u1 / 1 (visible) | binder at peak u1 | align end 1 / 2 / 3 | chi points | seconds |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def mean_of(vals, fmt="{:.3g}"):
        vals = [x for x in vals if x is not None and np.isfinite(x)]
        return fmt.format(np.mean(vals)) if vals else "-"
    g2 = {}
    for k, v in res.items():
        g2.setdefault((v["dataset"], v["arm"], v["nh"]), []).append(v)
    order_ds = ["planted20", "planted80", "planted500", "planted1000", "planted2000", "mnist7", "mnist14", "mnist28"]
    table = {}
    for (ds, arm, nh), vs in sorted(g2.items(), key=lambda kv: (order_ds.index(kv[0][0]) if kv[0][0] in order_ds else 99, kv[0][1], kv[0][2])):
        pk = lambda b, f: [f(v["peaks"][str(b)]) if v["peaks"][str(b)] else None for v in vs]
        pkh = lambda b, f: [f(v["peaks_h"][str(b)]) if v["peaks_h"].get(str(b)) else None for v in vs]
        row = dict(N=vs[0]["N"], n=len(vs), source=vs[0]["source"], rate=vs[0]["rate"], departed=float(np.mean([v["n_departed"] for v in vs])),
                   t_dep=[mean_of([v["departures"][str(b)]["step"] for v in vs]) for b in range(4)],
                   chi_peak=" / ".join(mean_of(pk(b, lambda p: p["chi_peak"])) for b in ("u1", 1)), lambda1=mean_of([v["lambda1_data"] for v in vs]),
                   chih_peak=" / ".join(mean_of(pkh(b, lambda p: p["chih_peak"])) for b in ("u1", 1)),
                   first=[mean_of([(v["peak_first"] or {}).get(k) for v in vs], f) for k, f in (("chi_peak", "{:.3g}"), ("w_at_peak", "{:.3f}"), ("w_half", "{:.3f}"), ("n_points_in_rise", "{:.0f}"), ("chih_peak", "{:.3g}"), ("tau_peak", "{:.3g}"), ("tauh_peak", "{:.3g}"), ("chiabs_peak", "{:.3g}"))],
                   w_half=" / ".join(mean_of(pk(b, lambda p: p["w_half"])) for b in ("u1", 1)), w_half_h=mean_of(pkh("u1", lambda p: p["w_half_h"])),
                   tau_peak=" / ".join([mean_of(pk("u1", lambda p: p["tau_peak"])), mean_of(pkh("u1", lambda p: p["tauh_peak"]))]),
                   binder=mean_of(pk("u1", lambda p: p["binder_at_peak"])), align=[mean_of(pk(b, lambda p: p["align_end"]), "{:.2f}") for b in (1, 2, 3)],
                   n_chi=mean_of([v["n_chi_points"] for v in vs], "{:.0f}"), seconds=mean_of([v["seconds"] for v in vs], "{:.0f}"))
        table[f"{ds}_{arm}_nh{nh}"] = row
        f = row["first"]
        lines.append(f"| {ds} | {arm} | {nh} | {row['N']:.0f} | {row['n']} | {row['source']} | {row['rate']:.3g} | {row['departed']:.2f} | {' / '.join(row['t_dep'])} | {row['chi_peak']} | {row['lambda1']} | {f[0]} | {f[1]} | {f[2]} | {f[3]} | {f[4]} | {f[5]} / {f[6]} | {f[7]} | {row['chih_peak']} | "
                     f"{row['w_half']} | {row['binder']} | {' / '.join(row['align'])} | {row['n_chi']} | {row['seconds']} |")
    lines += ["", "# Collapse (collapse.json): Bhattacharjee-Seno quality over the pooled range (smaller is better); null = no rescaling; 50 bootstrap draws over seeds", "",
              "| group | mode | quantity | sizes N | null quality (overlap) | mf w_c | mf quality (overlap) | mf / null | free a, b, w_c | free quality (overlap) | free / null | boot a (16 to 84) | boot b (16 to 84) | boot w_c (mf) | boot mf/null (16 to 84) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in coll.items():
        ba = r.get("boot_a", {}); bb = r.get("boot_b", {}); bw = r.get("boot_wc_mf", {}); br = r.get("boot_mf_over_null", {})
        lines.append(f"| {r['group']} | {r['mode']} | {r['key']} | {', '.join(f'{s:.0f}' for s in r['sizes'])} | {r['null']['quality_raw']:.4f} ({r['null']['overlap']:.2f}) | {r['mf']['wc']:.3f} | {r['mf']['quality_raw']:.4f} ({r['mf']['overlap']:.2f}) | {r['mf_over_null_raw']:.2f} | "
                     f"{r['free']['a']:.2f}, {r['free']['b']:.2f}, {r['free']['wc']:.3f} | {r['free']['quality_raw']:.4f} ({r['free']['overlap']:.2f}) | {r['free_over_null_raw']:.2f} | "
                     f"{ba.get('mean', float('nan')):.2f} ({ba.get('q16', float('nan')):.2f} to {ba.get('q84', float('nan')):.2f}) | {bb.get('mean', float('nan')):.2f} ({bb.get('q16', float('nan')):.2f} to {bb.get('q84', float('nan')):.2f}) | "
                     f"{bw.get('mean', float('nan')):.3f} +- {bw.get('sd', float('nan')):.3f} | {br.get('mean', float('nan')):.2f} ({br.get('q16', float('nan')):.2f} to {br.get('q84', float('nan')):.2f}) |")
    # the scout's own fits for the comparison
    sc = jload(SCOUT_ROOT / "collapse.json") if (SCOUT_ROOT / "collapse.json").exists() else {}
    lines += ["", "# The collapse scout's fits (results/e4_rkm_collapse/collapse.json) for the same groups", ""]
    for k in ("planted_paper_modeu1_chi", "planted_rbm_pcd_modeu1_chi", "mnist_paper_modeu1_chi", "mnist_rbm_pcd_modeu1_chi", "planted_paper_mode1_chiabs", "planted_rbm_pcd_mode1_chiabs"):
        r = sc.get(k)
        if r:
            lines.append(f"- {k}: null {r['null']['quality_raw']:.4f}, mf {r['mf']['quality_raw']:.4f} (w_c {r['mf']['wc']:.3f}), mf/null {r['mf_over_null_raw']:.2f}, free a {r['free']['a']:.2f} b {r['free']['b']:.2f} w_c {r['free']['wc']:.3f}, boot b {r.get('boot_b', {}).get('q16', float('nan')):.2f} to {r.get('boot_b', {}).get('q84', float('nan')):.2f}")
    (ROOT / "tables.md").write_text("\n".join(lines) + "\n"); jdump(table, ROOT / "finite_size.json")
    print("\n".join(lines))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    runs = all_runs(); coll = jload(ROOT / "collapse.json") if (ROOT / "collapse.json").exists() else {}
    meta = {k: (C.load_run(it["dir"]) + (it["source"],)) for k, it in runs.items()}
    cmap = plt.get_cmap("viridis")
    # 1. the collapse per family and arm: chi along u1 (visible and hidden), the connected chi along data mode 1, raw, mean field, free, tau
    for fname, members in FAMILIES.items():
        for arm in ARMS:
            sel = {k: v for k, v in meta.items() if v[1]["dataset"] in members and v[1]["arm"] == arm}
            if len({v[1]["dataset"] for v in sel.values()}) < 2:
                continue
            sizes = sorted({(round(v[1]["N"], 1), v[1]["nh"], v[1]["dataset"]) for v in sel.values()})
            fig, ax = plt.subplots(3, 4, figsize=(18, 11))
            panels = (("u1", "chi", "N_v chi along u1 (visible)"), ("u1", "chih", "N_h chi^h along v1 (hidden)"), (1, "chiabs", "connected N_v chi along data mode 1"))
            for rowi, (b, ck, bl) in enumerate(panels):
                r = coll.get(f"{fname}_{arm}_mode{b}_{ck}")
                for sz in sizes:
                    col = cmap((sizes.index(sz) + 0.5) / len(sizes))
                    for k, (M, cfg, src) in sel.items():
                        if (round(cfg["N"], 1), cfg["nh"], cfg["dataset"]) != sz:
                            continue
                        c = curves_of(M, cfg, {int(bb): v["step"] for bb, v in base.departures(M, cfg).items() if v["departed"]})[b]
                        if ck not in c:
                            continue
                        N = cfg["N"]; lab = f"N_v {cfg['n_v']} N_h {cfg['nh']} (N {N:.0f})" if cfg["seed"] == 0 else None
                        ax[rowi, 0].plot(c["w"], c[ck], "o-", ms=2, lw=0.7, color=col, label=lab)
                        ax[rowi, 3].plot(c["w"], c["tauh" if ck == "chih" else "tau"], "o-", ms=2, lw=0.7, color=col, label=lab)
                        if r:
                            ax[rowi, 1].plot((c["w"] - r["mf"]["wc"]) * N ** 0.5, c[ck] * N ** -0.5, "o-", ms=2, lw=0.7, color=col)
                            ax[rowi, 2].plot((c["w"] - r["free"]["wc"]) * N ** r["free"]["a"], c[ck] * N ** -r["free"]["b"], "o-", ms=2, lw=0.7, color=col)
                ax[rowi, 0].set_xlabel("w_eff"); ax[rowi, 0].set_ylabel(bl); ax[rowi, 0].legend(fontsize=6); ax[rowi, 0].axvline(1.0, color="k", ls=":", lw=0.8); ax[rowi, 0].set_yscale("log")
                ax[rowi, 3].set_xlabel("w_eff"); ax[rowi, 3].set_ylabel("sampler tau (sweeps)"); ax[rowi, 3].set_yscale("log")
                if r:
                    ax[rowi, 1].set_title(f"mean field: w_c {r['mf']['wc']:.3f}, quality {r['mf']['quality_raw']:.3f} (null {r['null']['quality_raw']:.3f})", fontsize=8)
                    ax[rowi, 1].set_xlabel("(w_eff - w_c) N^(1/2)"); ax[rowi, 1].set_ylabel("chi N^(-1/2)")
                    ax[rowi, 2].set_title(f"free: a {r['free']['a']:.2f} b {r['free']['b']:.2f} w_c {r['free']['wc']:.3f}, quality {r['free']['quality_raw']:.3f}", fontsize=8)
                    ax[rowi, 2].set_xlabel("(w_eff - w_c) N^a"); ax[rowi, 2].set_ylabel("chi N^(-b)")
            fig.suptitle(f"{fname}, {arm}: susceptibilities against the effective coupling, every seed (N {sizes[0][0]:.0f} to {sizes[-1][0]:.0f})"); fig.tight_layout()
            fig.savefig(ROOT / "figures" / f"collapse_{fname}_{arm}.png", dpi=110); plt.close(fig)
    # 2. the size dependence: peaks (visible, hidden), half-rise, tau peak against N over the whole range, with lambda_1 of the data
    an = jload(ROOT / "analysis.json")
    ft = jload(ROOT / "first_transition.json") if (ROOT / "first_transition.json").exists() else dict(table={})
    fig, ax = plt.subplots(1, 5, figsize=(22, 4))
    for arm, ls in (("paper", "-"), ("rbm_pcd", "--")):
        for fam, mk in (("planted", "o"), ("mnist", "^")):
            es = sorted([e for e in ft["table"].values() if e["arm"] == arm and e["dataset"].startswith(fam)], key=lambda e: e["N"])
            col = "C0" if arm == "paper" else "C2"
            for e in es:
                for r in e["rows"]:
                    ax[4].plot(e["N"], r["chi_peak"], mk, color=col, ms=4, alpha=0.6, mfc="none" if e["N"] >= 300 else col)
                for r in e["ft"]:
                    ax[4].plot(e["N"], r["chi_peak"], mk, color=col, ms=5)
                for r in e["pilots"]:
                    ax[4].plot(e["N"], r["chi_peak"], "x", color=col, ms=6)
            diag = [e for e in es if 0.8 <= e["nh"] / e["n_v"] <= 1.25 and e["gmean_resolved"]]
            if diag:
                ax[4].plot([e["N"] for e in diag], [e["gmean_resolved"] for e in diag], mk, ls=ls, color=col, lw=1.5, label=f"{fam} {arm}: N_h about N_v (resolved realizations)")
    Ns = np.array([20, 2000.0]); ax[4].plot(Ns, 1.6 * (Ns / 20) ** 0.5, ":", color="gray", label="N^(1/2) (mean field)")
    ax[4].set_xscale("log"); ax[4].set_yscale("log"); ax[4].set_xlabel("N = sqrt(N_v N_h)"); ax[4].set_ylabel("FIRST transition: N_v chi peak along u1"); ax[4].legend(fontsize=6)
    ax[4].set_title("filled: dense-cadence rows (ft) and the scout's rows; hollow: the landed rows sampled every 50; x: pilots", fontsize=8)
    fams = {"planted": [d for d in FAMILIES["planted_all"]], "mnist": [d for d in FAMILIES["mnist_all"]]}
    for arm, ls in (("paper", "-"), ("rbm_pcd", "--")):
        for fam, mk in (("planted", "o"), ("mnist", "^")):
            vs = [v for v in an.values() if v["dataset"] in fams[fam] and v["arm"] == arm]
            keys = sorted({(round(v["N"], 1), v["dataset"], v["nh"]) for v in vs})
            def agg(f):
                ys = []
                for key in keys:
                    vals = [f(v) for v in vs if (round(v["N"], 1), v["dataset"], v["nh"]) == key]; vals = [x for x in vals if x is not None and np.isfinite(x)]
                    ys.append(np.mean(vals) if vals else np.nan)
                return np.array(ys)
            Ns = np.array([k[0] for k in keys]); lab = f"{fam} {arm}"
            ax[0].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("chi_peak")), mk, ls=ls, label=lab)
            ax[1].plot(Ns, agg(lambda v: (v["peaks_h"].get("u1") or {}).get("chih_peak")), mk, ls=ls, label=lab)
            ax[2].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("w_half")), mk, ls=ls, label=lab)
            ax[3].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("tau_peak")), mk, ls=ls, label=lab)
            if arm == "paper":
                ax[0].plot(Ns, agg(lambda v: v.get("lambda1_data")), "x", ls=":", color="gray", label=f"{fam}: lambda_1 of the data" if fam == "planted" else None)
    for x, t in zip(ax, ("N_v chi peak along u1 (visible)", "N_h chi^h peak along v1 (hidden)", "w_eff at the chi half-rise, u1", "sampler tau peak, u1 (sweeps)")):
        x.set_xscale("log"); x.set_xlabel("N = sqrt(N_v N_h)"); x.set_ylabel(t)
    ax[0].set_yscale("log"); ax[1].set_yscale("log"); ax[3].set_yscale("log"); ax[2].axhline(1, color="k", ls=":", lw=0.8); ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "size_dependence.png", dpi=120); plt.close(fig)
    # 3. the cascade at the new sizes (seed 0): w_eff and chi of the tracked modes over training, the dense window visible
    for ds in list(NEW_DATASETS):
        sel = [(k, v) for k, v in meta.items() if v[1]["dataset"] == ds and v[1]["seed"] == 0 and v[2] == "bachtis"]
        if not sel:
            continue
        fig, ax = plt.subplots(3, len(sel), figsize=(5.5 * len(sel), 9), squeeze=False)
        for c, (k, (M, cfg, src)) in enumerate(sorted(sel, key=lambda kv: kv[1][1]["arm"])):
            st = M["step"]; cur = curves_of(M, cfg)
            for b, lab in enumerate(["mean", "cov 1", "cov 2", "cov 3", "cov 4 (bulk)"]):
                ax[0, c].plot(st, M[f"mode{b}_weff"], label=lab, lw=1.0)
                ax[1, c].plot(cur[b]["step"], cur[b]["chi"], "o-", ms=2, lw=0.8, label=lab)
                if "chih" in cur[b]:
                    ax[2, c].plot(cur[b]["step"], cur[b]["chih"], "o-", ms=2, lw=0.8, label=lab)
            ax[0, c].axhline(1.0, color="k", ls=":", lw=0.8); ax[0, c].set_title(f"{ds} {cfg['arm']} N_h {cfg['nh']} (N {cfg['N']:.0f})", fontsize=9)
            for rr in range(3):
                ax[rr, c].set_yscale("log"); ax[rr, c].set_xscale("symlog", linthresh=100)
            ax[2, c].set_xlabel("update"); ax[0, 0].set_ylabel("w_eff of the mode"); ax[1, 0].set_ylabel("N_v chi (visible)"); ax[2, 0].set_ylabel("N_h chi^h (hidden)"); ax[0, 0].legend(fontsize=6)
        fig.suptitle(f"{ds}: the cascade (seed 0, rate {RATE_FACTOR}x the scout's)"); fig.tight_layout(); fig.savefig(ROOT / "figures" / f"cascade_{ds}.png", dpi=110); plt.close(fig)
    print("figures written")


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_bachtis_agent",
             task="clln-edges E4 (task clln-e4-rkm-bachtis): the binarized Kirchhoff machine's cascade at Bachtis's sizes; CPU only, single-thread torch lanes on logical cores 12, 13, 14, 15, 30, 31 (six at most), no GPU process",
             proc_pattern="e4_rkm_bachtis.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=26, gpu_procs=8, note="logical cores 12, 13, 14, 15, 30, 31 only; the ngspice release replica on 9-11 / 25-27 is the first claim: two lanes SIGSTOPped whenever its 2 h pace exceeds 9.3 s per sample"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: a finite-size reading of effort 4's cascade question; rows costed in results/e4_rkm_bachtis/bench.json")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data"); sub.add_parser("declare"); sub.add_parser("schedule"); sub.add_parser("figures")
    s = sub.add_parser("bench"); s.add_argument("--datasets", nargs="+", default=list(SIZES)); s.add_argument("--arms", nargs="+", default=list(ARMS)); s.add_argument("--n-upd", type=int, default=20)
    s = sub.add_parser("pilot"); s.add_argument("--dataset", required=True); s.add_argument("--arm", required=True, choices=list(ARMS)); s.add_argument("--nh", type=int); s.add_argument("--steps", type=int, default=PILOT_STEPS)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--dataset", required=True); s.add_argument("--arm", required=True, choices=list(ARMS))
    s.add_argument("--nh", type=int, required=True); s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int)
    s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("queue"); s.add_argument("--datasets", nargs="+", default=list(SIZES))
    s = sub.add_parser("analyze"); s.add_argument("--boot", type=int, default=50)
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=6)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
