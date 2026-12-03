"""Task clln-e4-rkm-collapse: the finite-size collapse of the binarized Kirchhoff machine's cascade on real data, and the comparator's cost
(RESEARCH_PLAN.md effort 4 Q4, on the RKM scout's library clln_edges/rkm.py and driver experiments/e4_rkm.py, branch clln-e4-rkm).

The question. The RKM scout found the Bachtis cascade (Bachtis, Biroli, Decelle and Seoane, arXiv 2405.14689) in the paper's binarized
Kirchhoff machine (Guzman, Ciarella and Liu, arXiv 2509.15842) with its susceptibility and sampler signatures growing with N_h at N_v 20 only.
Bachtis's finite-size scaling hypothesis is the mean-field one, chi_N(beta) = N^(gamma / (nu d_u)) phi(N^(1 / (nu d_u)) |beta - beta_c|)
with N = sqrt(N_v N_h), gamma 1, nu 1/2, d_u 4 (both exponents 1/2), the control parameter the mode's singular value. Here the system size
spans a decade on each dataset through (N_v, N_h) grids, and the collapse is fitted against its null.

Datasets (`DATASETS`): planted +-1 patterns at N_v 20 (the scout's generator and parameters) and N_v 80; binarized MNIST at 7x7 (N_v 49)
and 14x14 (N_v 196) from the programme's loader (pixels / 255 area-pooled, threshold 0.5 -> +1 else -1), a class-balanced subset of the
training pool (600 per class, numpy default_rng(DATA_SEED)). Data modes as in the scout: mode 0 the mean direction, modes 1..4 the
covariance eigenvectors.

Arms: `paper` (the binarized Kirchhoff machine, linear law, PCD-1 product rule, beta 0.1) and `rbm_pcd` (the +-1 RBM control, PCD-1), from
the scout's ARMS. Added observables per checkpoint: the EFFECTIVE COUPLING of every tracked mode, w_eff, the mean-field linear-response
gain of the two-sweep Gibbs map along the mode at the paramagnetic point (for the circuit: hidden j relaxes to y_j = (v0/2) (W^T s)_j / M_j
with M_j = sum_i |w_ij| + |b_j| + g_leak and is binarized against N(0, sigma_t^2), so <h_j> = sqrt(2/pi) sqrt(beta N_v) (W^T s)_j / M_j to
first order; J = sqrt(2 beta N_v / pi) W / M_h, J' = sqrt(2 beta N_h / pi) W / M_v, w_eff(u) = sqrt(u^T J' J^T u); for the RBM J = J' = W, so
w_eff is the singular value and the mean-field critical value is 1 on both), the operating points the comparator sees (the relaxed voltage
minus the threshold, |z| / sigma_t and |z| in volts, over a data batch), the reconstruction log-likelihood proxy (log P(x | h(x)) under the
comparator's Gaussian threshold, the RBM's sigmoid), and the twin network's resistive dissipation at the data-clamped operating point.

Commands (results under results/e4_rkm_collapse/):
  data      build the four datasets and record their covariance spectra and gaps
  bench     one short run per dataset at the largest N_h for the cost per update and per checkpoint
  pilot     the first-departure check of the declared rates on a dataset (2000 updates, N_h 40, seed 0)
  declare / amend
  run       one row: --dataset D --arm A --nh N --seed S [--duty f]
  queue     print the declared run list
  analyze   departures, the mode series, the collapse fits (collapse.json, tables)
  figures   the figures
  comparator  Part 4 on ngspice (CPU): the StrongARM comparator with the PTM 65 nm cards at 1 V
  coord     the compute coordination file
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

EXP = "e4_rkm_collapse"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_collapse_agent.json")
K_MODES = base.K_MODES
N_TRACK = base.N_TRACK
DATA_SEED = 4242
MNIST_THRESHOLD = 0.5
PER_CLASS = 600

utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

DATASETS = {
    "planted20": dict(kind="planted", n_v=20, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    "planted80": dict(kind="planted", n_v=80, c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    "mnist7": dict(kind="mnist", pool=4, n_v=49),
    "mnist14": dict(kind="mnist", pool=2, n_v=196),
}

# the declared setting: the scout's SETTING with the collapse grid, denser chi checkpoints and more chains
SETTING = dict(
    v0=rkm.V0, sigma0=1e-3, g_leak=1e-4, noise_frac=0.5, beta_paper=0.1, grid=601, y_margin=1.0,
    sizes={"planted20": [10, 20, 40, 80, 160, 640], "planted80": [10, 40, 160, 640], "mnist7": [10, 40, 160, 640], "mnist14": [10, 40, 160, 640, 2560]},
    seeds=[0, 1, 2], batch=64, k_pcd=1, steps=20000, steps_mnist=30000, every=25, chi_every=250, chi_schedule=[(1500, 25), (3000, 50)], chi_sweeps=300, chi_chains=128,
    rbm_sigma0=0.01, rbm_batch=64, chunk_rows=16, op_rows=256,
)
ARMS = {"paper": base.ARMS["paper"], "rbm_pcd": base.ARMS["rbm_pcd"]}


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def data_path(name):
    return ROOT / "data" / f"{name}.npz"


def build_dataset(name):
    spec = DATASETS[name]
    if spec["kind"] == "planted":
        D = rkm.PlantedData(n_v=spec["n_v"], c=tuple(spec["c"]), noise=spec["noise"], n_samples=spec["n_samples"], seed=spec["seed"]).generate()
        return dict(spins=D["spins"], xi=D["xi"], c=D["c"])
    from clln_edges import data as cd
    d = cd.load_images("mnist", pool=spec["pool"])
    x, y = d[0], d[1]; pool_idx = d.train_pool
    rng = np.random.default_rng(DATA_SEED)
    idx = np.sort(np.concatenate([rng.choice(pool_idx[y[pool_idx] == c], PER_CLASS, replace=False) for c in range(10)]))
    s = np.where(x[idx] > MNIST_THRESHOLD, 1.0, -1.0).astype(np.float64)
    return dict(spins=s, indices=idx, labels=y[idx])


def get_data(name):
    p = data_path(name)
    if not p.exists():
        D = build_dataset(name); p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **D)
    D = dict(np.load(p))
    D.update(rkm.data_modes(D["spins"]))
    return D


def cmd_data(a):
    rep = {}
    for name in DATASETS:
        D = get_data(name); S = D["spins"]; n_v = S.shape[1]
        mean_dir = D["mean"] / np.linalg.norm(D["mean"])
        ce = D["cov_eig"]
        row = dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(D["mean"]).mean()),
                   cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)), cov_gaps=[float(ce[i] - ce[i + 1]) for i in range(K_MODES + 1)],
                   gap_over_bulk=[float((ce[i] - ce[i + 1]) / ce[K_MODES]) for i in range(K_MODES)],
                   mean_vs_cov_modes=np.abs(mean_dir @ D["cov_modes"][:, :K_MODES + 1]).tolist(),
                   chi_data=[float(mean_dir @ np.cov(S.T) @ mean_dir / n_v)] + [float(ce[b] / n_v) for b in range(K_MODES)])
        if "xi" in D:
            al = np.abs(D["cov_modes"][:, :K_MODES + 1].T @ D["xi"].T / math.sqrt(n_v))
            row["align_cov_modes_vs_planted"] = al.tolist()
        if "labels" in D:
            row["label_counts"] = np.bincount(D["labels"]).tolist(); row["threshold"] = MNIST_THRESHOLD
        rep[name] = row
        print(name, json.dumps({k: v for k, v in row.items() if k not in ("align_cov_modes_vs_planted", "mean_vs_cov_modes")}))
    jdump(rep, ROOT / "data" / "data_report.json")


# ---------------------------------------------------------------------------------------------------------------------
# runs
# ---------------------------------------------------------------------------------------------------------------------
def run_id(dataset, arm, nh, seed, tag=""):
    return f"{dataset}_{arm}_nh{nh}_s{seed}{('_' + tag) if tag else ''}"


def make_rkm(n_v, n_h, seed, device, setting):
    T = base.temperature_of(n_v, setting["sigma0"], setting["g_leak"], setting["noise_frac"], setting["v0"])
    cfg = rkm.RKMConfig(n_v=n_v, n_h=n_h, law="linear", form="binarized", v0=setting["v0"], temperature=T, beta_paper=setting["beta_paper"],
                        g_leak=setting["g_leak"], sigma0=setting["sigma0"], grid=setting["grid"], y_margin=setting["y_margin"], seed=seed)
    m = rkm.TwinRKM(cfg, rkm.LinearLaw(), device=device); m.chunk_rows = int(setting["chunk_rows"])
    return m


def effective_coupling(model, U, k, is_rbm, beta_paper):
    """w_eff of the first k left singular vectors (the module docstring): the mean-field two-sweep gain along u_alpha, sqrt(u^T J' J^T u)."""
    W = model.W.detach().double()
    if is_rbm:
        J = W; Jp = W
    else:
        n_v, n_h = W.shape
        Mh = W.abs().sum(0) + model.b.abs() + model.cfg.g_leak
        Mv = W.abs().sum(1) + model.a.abs() + model.cfg.g_leak
        J = math.sqrt(2 * beta_paper * n_v / math.pi) * W / Mh[None, :]
        Jp = math.sqrt(2 * beta_paper * n_h / math.pi) * W / Mv[:, None]
    G = (Jp @ J.T).cpu().numpy()
    out = []
    for al in range(k):
        u = U[:, al]; g = float(u @ G @ u)
        out.append(math.sqrt(max(g, 0.0)))
    return out



def connected_moments(Mf, n_v):
    """The moments of the magnetization samples Mf (samples, k) along k directions: <|m|>, <m>, <m^2>, <m^4>, the Binder-type ratio
    <m^4> / <m^2>^2 (a size-invariant at a critical point) and the connected susceptibility chiabs = N_v (<m^2> - <|m|>^2), which removes the
    cluster-hopping term of a bimodal mode (Bachtis's finite-size form); the scout's chi = N_v var(m) keeps that term. The landing (task
    clln-e4-rkm-collapse-land) factored this arithmetic out of Run.chi_and_tau unchanged so it can be tested on a synthetic sample."""
    mabs = np.abs(Mf).mean(0); mmean = Mf.mean(0)
    m2 = (Mf ** 2).mean(0); m4 = (Mf ** 4).mean(0)
    binder = m4 / np.maximum(m2 * m2, 1e-30)
    chiabs = n_v * (m2 - mabs * mabs)
    return mabs, mmean, m2, m4, binder, chiabs


class Run:
    """One row: dataset, arm (paper | rbm_pcd), N_h, seed; the scout's observables plus the collapse task's."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None, duty=1.0):
        self.dataset, self.arm, self.nh, self.seed, self.device = dataset, arm, nh, seed, device
        self.duty = float(duty); self.spec = ARMS[arm]; self.setting = setting; self.tag = tag
        self.steps = steps or (setting.get("steps_mnist", setting["steps"]) if DATASETS[dataset]["kind"] == "mnist" else setting["steps"]); self.every = every or setting["every"]
        self.id = run_id(dataset, arm, nh, seed, tag); self.dir = ROOT / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        D = get_data(dataset); self.D = D
        n_v = D["spins"].shape[1]; self.n_v = n_v; self.N = math.sqrt(n_v * nh)
        mean_dir = D["mean"] / np.linalg.norm(D["mean"])
        self.modes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :K_MODES]], 1)
        self.is_rbm = self.spec["model"] == "rbm"
        self.half = 1.0 if self.is_rbm else 0.5 * setting["v0"]
        self.gen = torch.Generator(device=device).manual_seed(1000 + seed)
        self.rng = np.random.default_rng(seed)
        self.rate = rates[dataset][arm]
        if self.is_rbm:
            self.X = torch.tensor(D["spins"], device=device, dtype=torch.float32)
            self.model = rkm.BinaryRBM(n_v, nh, setting["rbm_sigma0"], seed, device=device); self.batch = setting["rbm_batch"]
        else:
            self.X = torch.tensor(D["spins"] * self.half, device=device, dtype=torch.float64)
            self.model = make_rkm(n_v, nh, seed, device, setting); self.batch = setting["batch"]
        self.W_init = self.model.W.detach().cpu().numpy().copy()
        self.bulk = rkm.bulk_edge_mc(float(self.W_init.std()), n_v, nh)
        idx = self.rng.choice(self.X.shape[0], self.batch, replace=True)
        self.x_free = self.X[idx].clone(); self.y_free = None; self.k = setting["k_pcd"]
        self.op_idx = np.random.default_rng(99 + seed).choice(self.X.shape[0], setting["op_rows"], replace=False)
        self.metrics = []; self.svals = []; self.vecs = []
        self.config = dict(dataset=dataset, arm=arm, spec=self.spec, nh=nh, n_v=n_v, N=self.N, seed=seed, steps=self.steps, every=self.every, rate=self.rate,
                           batch=self.batch, k=self.k, setting=setting, bulk=self.bulk, id=self.id, tag=tag,
                           temperature=getattr(getattr(self.model, "cfg", None), "temperature", None))
        jdump(self.config, self.dir / "config.json")

    def minibatch(self):
        return self.X[self.rng.choice(self.X.shape[0], self.batch, replace=False)]

    def update(self):
        m = self.model
        if self.is_rbm:
            xb = self.minibatch(); dm = m.data_moments(xb)
            self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
            th = torch.tanh(self.x_free @ m.W + m.b[None])
            dW = self.rate * (dm["xy"] - self.x_free.T @ th / self.x_free.shape[0]); da = self.rate * (dm["x"] - self.x_free.mean(0)); db = self.rate * (dm["y"] - th.mean(0))
            m.apply(dW, da, db); return
        xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
        sd = m.pair_stats_from_samples(xb, yd)
        self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
        sf = m.pair_stats_from_samples(self.x_free, self.y_free)
        s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
        m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), -self.rate * sa * (sd["da2"] - sf["da2"]), -self.rate * sb * (sd["db2"] - sf["db2"]))

    # ----- observables ----------------------------------------------------------------------------------------------
    def chi_and_tau(self, U, k):
        m = self.model; S = self.setting; B = S["chi_chains"]; n = S["chi_sweeps"]
        gen = torch.Generator(device=self.device).manual_seed(777 + self.seed)
        idx = self.rng.choice(self.X.shape[0], B, replace=True); x = self.X[idx].clone()
        Uk = torch.tensor(U[:, :k], device=self.device, dtype=self.X.dtype)
        ms = []
        for t in range(n):
            x, _ = m.gibbs(x, 1, gen)
            ms.append(((x / self.half) @ Uk / self.n_v))
        M = torch.stack(ms).cpu().numpy()
        burn = n // 4
        chi = self.n_v * M[burn:].reshape(-1, k).var(0)
        tau = [rkm.integrated_autocorr(M[burn:, :, al]) for al in range(k)]
        Mf = M[burn:].reshape(-1, k)
        mabs, mmean, m2, m4, binder, chiabs = connected_moments(Mf, self.n_v)
        return chi.tolist(), tau, mabs.tolist(), binder.tolist(), dict(mmean=mmean.tolist(), m2=m2.tolist(), m4=m4.tolist(), chiabs=chiabs.tolist())

    def operating_points(self):
        """What the comparator sees and what the network dissipates, over op_rows data rows: the relaxed hidden voltage z_h (volts, before the
        threshold), |z_h| / sigma_t, the same for the visible layer after one hidden sample, the reconstruction log-likelihood proxy per spin,
        and the twin network's dissipated power at the data-clamped point (x data, y the binarized hidden state)."""
        m = self.model; x = self.X[self.op_idx]
        gen = torch.Generator(device=self.device).manual_seed(31 + self.seed)
        if self.is_rbm:
            h = x @ m.W + m.b[None]
            ph = torch.sigmoid(2 * h); y = 2 * (torch.rand(ph.shape, generator=gen, device=ph.device, dtype=ph.dtype) < ph).to(x.dtype) - 1
            v = y @ m.W.T + m.a[None]
            rec = torch.nn.functional.logsigmoid(2 * v * x).mean()
            return dict(z_h_abs_mean=float(h.abs().mean()), z_h_over_sigma_median=float(h.abs().median()), z_v_over_sigma_median=float(v.abs().median()),
                        recon_loglik_per_spin=float(rec), p_net_W=float("nan"), p_net_pair_mean_W=float("nan"))
        sig_h = m.half / math.sqrt(m.cfg.beta_paper * m.cfg.n_v); sig_v = m.half / math.sqrt(m.cfg.beta_paper * m.cfg.n_h)
        zh = m.relax_y(x); yb = m.binarize(zh, m.cfg.n_v, gen); zv = m.relax_x(yb)
        normal = torch.distributions.Normal(0.0, 1.0)
        rec = normal.cdf((zv * torch.sign(x)) / sig_v).clamp_min(1e-12).log().mean()
        # dissipation: every pair carries 2 |w| d^2 (two edges at +-d), the bias pairs the same, the leaks g x^2 (twin-summed)
        s = m.sgn(m.W); wa = m.W.abs()
        d = x[:, :, None] - s[None] * yb[:, None, :]
        P = (2 * wa[None] * d * d).sum((1, 2))
        sa, sb = m.sgn(m.a), m.sgn(m.b)
        P = P + (2 * m.a.abs()[None] * (x - (sa * m.half)[None]) ** 2).sum(1) + (2 * m.b.abs()[None] * (yb - (sb * m.half)[None]) ** 2).sum(1)
        P = P + 2 * m.cfg.g_leak * ((x * x).sum(1) + (yb * yb).sum(1))
        return dict(z_h_abs_mean=float(zh.abs().mean()), z_h_over_sigma_median=float((zh.abs() / sig_h).median()), z_h_abs_q10_V=float(zh.abs().quantile(0.1)),
                    z_h_abs_q50_V=float(zh.abs().median()), z_v_abs_q50_V=float(zv.abs().median()), z_v_over_sigma_median=float((zv.abs() / sig_v).median()),
                    sigma_t_h_V=sig_h, sigma_t_v_V=sig_v, recon_loglik_per_spin=float(rec), p_net_W=float(P.mean()),
                    p_net_pair_mean_W=float(P.mean() / (m.cfg.n_v * m.cfg.n_h)), w_abs_mean_S=float(wa.mean()), M_h_mean_S=float((wa.sum(0) + m.b.abs()).mean()))

    def chi_due(self, step):
        S = self.setting
        if step == self.steps or step % S["chi_every"] == 0:
            return True
        for until, every in S.get("chi_schedule", []):
            if step <= until:
                return step % every == 0
        return False

    def checkpoint(self, step):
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
        weff = effective_coupling(self.model, U, kk, self.is_rbm, self.setting["beta_paper"])
        for i in range(kk):
            row[f"best_mode_u{i + 1}"] = int(np.argmax(al[i])); row[f"align_u{i + 1}"] = float(al[i].max()); row[f"weff_u{i + 1}"] = weff[i]
        for b in range(K_MODES + 1):
            col = al[:, b]; j = int(np.argmax(col))
            row[f"mode{b}_sv_index"] = j; row[f"mode{b}_align"] = float(col.max()); row[f"mode{b}_sv"] = float(Sv[j]); row[f"mode{b}_weff"] = weff[j]
        if self.chi_due(step):
            chi, tau, mabs, binder, raw = self.chi_and_tau(U, kk)
            for i in range(kk):
                row[f"chi_u{i + 1}"] = chi[i]; row[f"tau_u{i + 1}"] = tau[i]; row[f"mabs_u{i + 1}"] = mabs[i]; row[f"binder_u{i + 1}"] = binder[i]
                for key in ("mmean", "m2", "m4", "chiabs"):
                    row[f"{key}_u{i + 1}"] = raw[key][i]
            row.update(self.operating_points())
        self.metrics.append(row); self.svals.append(Sv.copy()); self.vecs.append(U[:, :kk].copy())
        return row

    def save(self):
        keys = sorted({k for r in self.metrics for k in r}, key=lambda s: (s != "step", s))
        with open(self.dir / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in self.metrics:
                w.writerow({k: r.get(k, "") for k in keys})
        np.savez(self.dir / "spectra.npz", steps=np.array([r["step"] for r in self.metrics]), svals=np.array(self.svals, dtype=object) if len({len(s) for s in self.svals}) > 1 else np.array(self.svals),
                 W_final=self.model.W.detach().cpu().numpy(), W_init=self.W_init, a=self.model.a.detach().cpu().numpy(), b=self.model.b.detach().cpu().numpy())

    def train(self):
        self.t0 = time.time()
        log(self.dir, f"start {self.id} N {self.N:.1f} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device}")
        r = self.checkpoint(0); log(self.dir, f"step 0 sv1 {r['sv1']:.4g} bulk99 {self.bulk['q99']:.4g} weff1 {r['weff_u1']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g}")
        for step in range(1, self.steps + 1):
            t_u = time.time(); self.update()
            if self.duty < 1.0 and self.device != "cpu":
                torch.cuda.synchronize(); time.sleep((time.time() - t_u) * (1.0 / self.duty - 1.0))
            if step % self.every == 0 or step == self.steps:
                r = self.checkpoint(step)
                if step % 1000 == 0 or step == self.steps:
                    log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} {r['sv3']:.4g} med {r['sv_median']:.4g} align {r['align_u1']:.2f} {r['align_u2']:.2f} {r['align_u3']:.2f} "
                                  f"weff1 {r['mode1_weff']:.3g} chi1 {r.get('chi_u1', float('nan')):.3g} tau1 {r.get('tau_u1', float('nan')):.3g} {time.time() - self.t0:.0f}s")
                    self.save()
        self.save()
        log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------------------
# rates, declaration, queue
# ---------------------------------------------------------------------------------------------------------------------
SCOUT_RATES = dict(paper=1.2750000000000002e-05, rbm_pcd=0.000159375)     # results/e4_rkm/sized_rates.json (local_linear_binarized, rbm)


def rates_path():
    return ROOT / "rates.json"


def get_rates():
    if rates_path().exists():
        return jload(rates_path())
    r = {name: dict(SCOUT_RATES) for name in DATASETS}
    jdump(r, rates_path()); return r


def cmd_bench(a):
    out = {}
    rates = get_rates()
    for name in a.datasets:
        nh = max(SETTING["sizes"][name])
        for arm in ARMS:
            r = Run(name, arm, nh, 0, a.device, SETTING, rates, steps=200, tag="bench", every=100)
            t = time.time(); r.train(); dt = time.time() - t
            out[f"{name}_{arm}_nh{nh}"] = dict(seconds_200_updates_3_checkpoints=dt, est_full_run_min=dt / 200 * SETTING["steps"] / 60 * 0.7 + (SETTING["steps"] // SETTING["chi_every"]) * (dt / 3) / 60 * 0.3)
            print(name, arm, nh, f"{dt:.1f} s for 200 updates with 3 chi checkpoints")
    jdump(out, ROOT / "bench.json")


def cmd_pilot(a):
    """The first-departure fraction of the declared rates on a dataset (both arms, N_h 40, seed 0, 2000 updates)."""
    rates = get_rates(); out = {}
    for arm in ARMS:
        r = Run(a.dataset, arm, a.nh, 0, a.device, SETTING, rates, steps=a.steps, tag="pilot", every=50)
        r.train()
        dep = base.pilot_departures(r)
        M = {k: np.array([m.get(k, np.nan) for m in r.metrics]) for k in r.metrics[-1]}
        out[arm] = dict(departures=dep, rate=r.rate, weff1_end=float(r.metrics[-1]["mode1_weff"]), sv1_end=float(r.metrics[-1]["sv1"]),
                        align_end=[float(r.metrics[-1][f"mode{b}_align"]) for b in range(5)])
        print(a.dataset, arm, out[arm])
    p = ROOT / "pilots" / f"{a.dataset}.json"; jdump(out, p)


def cmd_declare(a):
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-collapse", setting=SETTING, datasets=DATASETS, rates=get_rates(), data_seed=DATA_SEED, mnist_threshold=MNIST_THRESHOLD,
        per_class=PER_CLASS,
        construction="the RKM scout's binarized Kirchhoff machine (clln_edges/rkm.py TwinRKM, form binarized, linear law, beta 0.1, PCD-1 product rule, minibatch 64, init N(0, 1e-3 S), biases 0, v0 1 V, leak 1e-4 S) and its +-1 RBM control (BinaryRBM, PCD-1, init N(0, 0.01)); results/e4_rkm/declared.json for every clause not restated here",
        sizes="N = sqrt(N_v N_h): planted20 N_h 10, 20, 40, 80, 160, 640 (N 14 to 113), planted80 N_h 10, 40, 160, 640 (28 to 226), mnist7 N_h 10, 40, 160, 640 (22 to 177), mnist14 N_h 10, 40, 160, 640, 2560 (44 to 708); 3 seeds each; the whole grid spans N 14 to 708 (1.7 decades), each dataset 0.9 to 1.2 decades",
        rate_rule="the scout's sized rates (paper 1.275e-5 S per unit contrast, rbm 1.59e-4) on every dataset unless a pilot (N_h 40, seed 0, 6000 updates) puts the first coupling mode's departure outside 3 to 30 percent of the 20000-update budget, in which case the dataset's rate is rescaled to put it at 8 percent and recorded in rates.json before any row of that dataset",
        observables=dict(
            scout="the scout's: the SVD every 25 updates, the departure criterion (1.3x the live bulk edge, alignment 0.8, held 5 checkpoints), the alignments, chi_alpha = N_v var(m_alpha) and the sampler's integrated autocorrelation time along the first six left singular vectors over 300 sweeps of 128 free chains at every 25 updates up to 1500, every 50 up to 3000 and every 250 after (the MNIST pilots put the first transition, along the mean direction, inside the first 1000 updates at the scout's rate; pilots/*.json)",
            budget_steps="20000 updates on the planted data, 30000 on MNIST (the mnist14 pilot at N_h 160 encodes the three covariance modes between 10000 and 15000 updates at the scout's rate, the N_h 40 pilot none within 6000)",
            modes="two readings of a mode: Bachtis's (the model's own left singular vectors u1, u2, u3 whatever they align with: on MNIST u1 is the data mean) and the scout's (the singular vector best aligned with each data mode: 0 the mean, 1 to 3 the covariance modes); the collapse is fitted on both",
            weff="the effective coupling of every tracked mode: the mean-field two-sweep gain along the mode at the paramagnetic point, sqrt(u^T J' J^T u) with J = sqrt(2 beta N_v/pi) W/M_h and J' = sqrt(2 beta N_h/pi) W/M_v for the circuit (M the node conductance sums), J = J' = W for the RBM (its singular value); the mean-field critical value is 1 on both. This is the control parameter of the collapse (Bachtis's w_1, made dimensionless for the circuit, whose binarized dynamics are invariant under a global scaling of W)",
            binder="<m^4>/<m^2>^2 along each mode from the same chains",
            comparator_ops="over 256 fixed data rows at every chi checkpoint: the relaxed voltage before the threshold |z| (volts, median and 10th percentile) and |z|/sigma_t for both layers; the reconstruction log-likelihood proxy log P(x | h(x)) per spin (the comparator's Gaussian threshold for the circuit, the sigmoid for the RBM); the twin network's dissipated power at the data-clamped point, 2 sum |w| d^2 over the pairs plus biases and leaks, in watts at the declared conductance scale",
            collapse="per dataset and arm, mode 1 (and 2, 3 where departed on every size): the chi and tau series against w_eff along training from every seed; the scaling form chi N^(-b) = f((w_eff - w_c) N^(a)) with N = sqrt(N_v N_h); fits (i) mean field a = b = 1/2 with w_c free, (ii) a, b, w_c free inside the physical box a in [0, 1.5], b in [0, 1], (iii) the null a = b = 0 (no rescaling); the collapse quality is the Bhattacharjee-Seno measure (the mean absolute deviation of each size's rescaled curve from the interpolated curves of the other sizes over their overlap, normalized by the pooled chi range); the same for tau with its own exponents; uncertainties by a bootstrap over seeds (100 draws); the chi peak height and the chi half-rise w_eff against N for the direct size dependence",
        ),
        predictions=dict(
            circuit="the binarized machine's chi rise along mode 1 sharpens with N and its peak grows; the collapse with the mean-field exponents is better than the null by a factor 2 or more in the quality measure on every dataset, with w_c within 0.8 to 1.3 (the comparator's linearization is the paramagnetic one, biases shift it); the fitted a within 0.3 to 0.7; the RBM control the same with w_c 1.0 to 1.15 (the scout's half-rise values); if the circuit's quality is not better than the null on the real data while the RBM's is, the scout's N_h trend was a budget effect",
            mnist="binarized MNIST has smaller relative gaps than the planted data (data_report.json), so the later modes depart later and less cleanly; mode 1 (the thickness or stroke direction) departs on every size within the budget",
            comparator="a 65 nm StrongARM latch costs about 10 to 50 fJ per decision at 1 V with a leakage of order 10 nW; at the declared conductance scale (|w| 1e-3 S, v0 1 V) the twin network dissipates about 1 mW per conducting pair, so the comparators' power (N_v + N_h decisions per sweep at a GHz clock, tens of uW per spin) is 2 to 3 orders of magnitude BELOW the network's; the network's cost falls with the conductance scale (the binarized dynamics are scale-free) until its RC settle time reaches the comparator's clock, where the two become comparable",
        ),
        comparator=dict(circuit="the StrongARM latch (Kobayashi 1993; Razavi, IEEE SSC Magazine 2015): one clocked tail nMOS, a differential input pair, a cross-coupled nMOS pair, a cross-coupled pMOS pair, four precharge pMOS (11 transistors), plus two output inverters (4) and the pair's two rail switches (2 transmission gates, 4): 19 transistors per binarized spin; the SR latch that would hold the decision across the clock's precharge phase (8, NAND form) is counted and not simulated",
                        cards="the PTM 65 nm BSIM4 cards (NMOS_65 at W 1 um, PMOS_65 at W 2 um, L 65 nm, capmod 2) at Vdd 1 V; clock 1 GHz (0.5 ns precharge, 0.5 ns evaluation), inputs at the common mode 0.5 V (the node level v0/2) with the differential |z| of 1, 10, 100 mV; outputs loaded by 10 fF (the switch gates); read on ngspice: the decision time, the energy per decision from the rail, the leakage in the precharge and the evaluated states, the input-referred offset by a differential sweep",
                        scaling="energy per update = (2 N_h + N_v) decisions (the data hidden step and one free sweep) times E_comp; the network's dissipation from the runs' p_net_W; the conductance scale at which the network's RC settle time (C_node 50 fF per the pixel-physical task) equals the comparator's clock half-period"),
        budget=dict(hours=48, rows="paper and rbm_pcd at the grid above, 3 seeds: 36 + 24 + 24 + 30 = 114 runs", cut_order=["mnist14 N_h 2560", "the N_h 640 rows", "the third seed of every N_h 10 row"],
                    compute="the bench (bench.json) puts every run at 0.2 to 4 min on TWO CPU THREADS (the closed-form relaxation and the chi chains are small matmuls), so the campaign runs on the granted CPU cores only, two lanes (cores 14, 15 and 30, 31, CUDA hidden), and the GPU grant is not used: the pixel-design run keeps the card alone; ngspice on cores 12, 13"),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


def cmd_run(a):
    rates = get_rates()
    r = Run(a.dataset, a.arm, a.nh, a.seed, a.device, SETTING, rates, steps=a.steps, tag=a.tag, every=a.every, duty=a.duty)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    rows = []
    for name in a.datasets:
        for nh in SETTING["sizes"][name]:
            for s in SETTING["seeds"]:
                for arm in ARMS:
                    rows.append(f"{name} {arm} {nh} {s}")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# analysis: departures, series, the collapse
# ---------------------------------------------------------------------------------------------------------------------
def load_run(d):
    rows = list(csv.DictReader(open(d / "metrics.csv")))
    M = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}
    return M, jload(d / "config.json")


def finished_runs():
    out = {}
    for p in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "pilot" in d.name or "bench" in d.name or "smoke" in d.name:
            continue
        if "done" not in open(d / "log.txt").read():
            continue
        out[d.name] = d
    return out


def mode_curve(M, b, n_v=1.0):
    """(w_eff, chi, tau, binder, step) along data mode b at the chi checkpoints. chi and chiabs are multiplied by n_v (Bachtis's
    normalization m = u.x / sqrt(N_v): the paramagnetic level is 1 at every N_v, so curves of different N_v pool; the scout's chi is 1/N_v there)."""
    chi = base.mode_series(M, b, "chi") * n_v; tau = base.mode_series(M, b, "tau"); bind = base.mode_series(M, b, "binder")
    chiabs = base.mode_series(M, b, "chiabs") * n_v; mmean = base.mode_series(M, b, "mmean"); mabs = base.mode_series(M, b, "mabs")
    w = M[f"mode{b}_weff"]; fin = np.isfinite(chi)
    return dict(w=w[fin], chi=chi[fin], chiabs=chiabs[fin], mmean=mmean[fin], mabs=mabs[fin], tau=tau[fin], binder=bind[fin], step=M["step"][fin], align=M[f"mode{b}_align"][fin])


def u_curve(M, i, n_v=1.0):
    """(w_eff, chi, tau, binder, step, align) along the model's own i-th left singular vector (Bachtis's mode i) at the chi checkpoints;
    chi and chiabs times n_v as in mode_curve."""
    chi = M[f"chi_u{i}"] * n_v; fin = np.isfinite(chi)
    return dict(w=M[f"weff_u{i}"][fin], chi=chi[fin], chiabs=M[f"chiabs_u{i}"][fin] * n_v, mmean=M[f"mmean_u{i}"][fin], mabs=M[f"mabs_u{i}"][fin], tau=M[f"tau_u{i}"][fin],
                binder=M[f"binder_u{i}"][fin], step=M["step"][fin], align=M[f"align_u{i}"][fin], best_mode=M[f"best_mode_u{i}"][fin])


MIN_OVERLAP = 0.5


def bs_quality(curves, a, b, wc, key="chi", q=1, raw=False):
    """Bhattacharjee-Seno collapse quality: curves = list of (N, w, y); rescale x = (w - wc) N^a, y' = y N^(-b); for every point of every
    curve inside the x-range of another curve, |y'_i - interp_j(x_i)|; the mean over pairs, normalized by the pooled range of y'."""
    rs = []
    for N, w, y in curves:
        x = (w - wc) * N ** a; yy = y * N ** (-b)
        o = np.argsort(x); rs.append((x[o], yy[o]))
    allY = np.concatenate([r[1] for r in rs]); scale = float(allY.max() - allY.min()) if allY.size else 1.0
    tot = 0.0; n = 0; n_all = 0
    for i, (xi, yi) in enumerate(rs):
        for j, (xj, yj) in enumerate(rs):
            if i == j or len(xj) < 2:
                continue
            n_all += len(xi)
            m = (xi >= xj[0]) & (xi <= xj[-1])
            if not m.any():
                continue
            tot += float((np.abs(yi[m] - np.interp(xi[m], xj, yj)) ** q).sum()); n += int(m.sum())
    if not n:
        return (2.0, 0, 2.0, 0.0) if raw else (2.0, 0)   # no overlap at all: worse than any real deviation (the measure is at most 1 by construction)
    val0 = (tot / n) ** (1 / q) / max(scale, 1e-30)
    # a rescaling that pushes the curves apart until only their flat tails overlap is a trivial optimum of the overlap measure: below a
    # pair-overlap fraction of MIN_OVERLAP the measure is penalized by the missing fraction (a point without a partner counts as the range);
    # the penalized value drives the fits, the raw value and the overlap fraction are reported beside every fit
    f_ov = n / max(n_all, 1)
    val = val0 + ((MIN_OVERLAP - f_ov) / MIN_OVERLAP if f_ov < MIN_OVERLAP else 0.0)
    return (val, n, val0, f_ov) if raw else (val, n)


def fit_collapse(curves, mode="free", a0=0.5, b0=0.5, wc0=1.0):
    from scipy.optimize import minimize
    if mode == "null":
        return _fit_record(curves, 0.0, 0.0, wc0)
    if mode == "mf":
        f = lambda p: bs_quality(curves, 0.5, 0.5, p[0])[0] if 0.0 <= p[0] <= 5.0 else 1e3
        grid = np.linspace(0.2, 3.0, 29); q = [f([w]) for w in grid]          # a coarse scan, then a local polish from the best grid point
        w0 = grid[int(np.argmin(q))]
        r = minimize(f, [w0], method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=200))
        return _fit_record(curves, 0.5, 0.5, float(r.x[0]))
    # the free fit inside the physical box: a in [0, 1.5] (the rise sharpens with N or not at all), b in [0, 1] (chi grows with N at the
    # critical point and is bounded by N_v); outside the box the measure has degenerate optima (b = 2 squashes every large curve to zero)
    f = lambda p: bs_quality(curves, p[0], p[1], p[2])[0] if (0.0 <= p[0] <= 1.5 and 0.0 <= p[1] <= 1.0 and 0.0 <= p[2] <= 5.0) else 1e3
    best = None
    starts = [(aa, b0, w0) for w0 in (wc0, 0.6, 1.5) for aa in (0.25, 0.5, 1.0)] if a0 is None else [(a0, b0, wc0)]
    for aa, bb, w0 in starts:
        r = minimize(f, [aa, bb, w0], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-5, maxiter=600))
        if best is None or r.fun < best.fun:
            best = r
    return _fit_record(curves, float(best.x[0]), float(best.x[1]), float(best.x[2]))


def _fit_record(curves, a, b, wc):
    val, n, val0, f_ov = bs_quality(curves, a, b, wc, raw=True)
    return dict(a=a, b=b, wc=wc, quality=float(val), quality_raw=float(val0), overlap=float(f_ov), n_pairs=int(n))


def collapse_group(runs_meta, key="chi", b_mode=1, boot=100, seed=0, wmax=None):
    """runs_meta: list of dict(N, nh, seed, curve) for one dataset and arm; fits on the pooled seeds (every seed its own curve) and a
    bootstrap over seeds."""
    curves = []
    for r in runs_meta:
        c = r["curve"]; y = c[key]; w = c["w"]; m = np.isfinite(y) & np.isfinite(w)
        if wmax is not None:
            m &= w <= wmax
        if m.sum() >= 3:
            curves.append((r["N"], w[m], y[m]))
    if len({round(c[0], 3) for c in curves}) < 2:
        return None
    out = dict(n_curves=len(curves), sizes=sorted({round(c[0], 2) for c in curves}))
    out["null"] = fit_collapse(curves, "null"); out["mf"] = fit_collapse(curves, "mf"); out["free"] = fit_collapse(curves, "free", a0=None, wc0=out["mf"]["wc"])
    out["mf_over_null"] = out["null"]["quality"] / max(out["mf"]["quality"], 1e-30)
    out["free_over_null"] = out["null"]["quality"] / max(out["free"]["quality"], 1e-30)
    out["mf_over_null_raw"] = out["null"]["quality_raw"] / max(out["mf"]["quality_raw"], 1e-30)
    out["free_over_null_raw"] = out["null"]["quality_raw"] / max(out["free"]["quality_raw"], 1e-30)
    rng = np.random.default_rng(seed); seeds = sorted({r["seed"] for r in runs_meta}); bs = []
    for _ in range(boot):
        pick = rng.choice(seeds, len(seeds), replace=True)
        cv = []
        for s in pick:
            for r in runs_meta:
                if r["seed"] == s:
                    c = r["curve"]; y = c[key]; w = c["w"]; m = np.isfinite(y) & np.isfinite(w)
                    if wmax is not None:
                        m &= w <= wmax
                    if m.sum() >= 3:
                        cv.append((r["N"] * (1 + 1e-9 * rng.random()), w[m], y[m]))
        if len({round(c[0], 1) for c in cv}) >= 2:
            mf = fit_collapse(cv, "mf"); fr = fit_collapse(cv, "free", a0=out["free"]["a"], b0=out["free"]["b"], wc0=out["free"]["wc"])
            bs.append(dict(a=fr["a"], b=fr["b"], wc=fr["wc"], wc_mf=mf["wc"], q_free=fr["quality_raw"], q_mf=mf["quality_raw"], q_null=fit_collapse(cv, "null")["quality_raw"]))
    if bs:
        for k in ("a", "b", "wc", "wc_mf"):
            v = np.array([x[k] for x in bs]); out[f"boot_{k}"] = dict(mean=float(v.mean()), sd=float(v.std()), q16=float(np.quantile(v, 0.16)), q84=float(np.quantile(v, 0.84)))
        ratio = np.array([x["q_null"] / max(x["q_mf"], 1e-30) for x in bs]); out["boot_mf_over_null"] = dict(mean=float(ratio.mean()), q16=float(np.quantile(ratio, 0.16)), q84=float(np.quantile(ratio, 0.84)))
        ratio = np.array([x["q_null"] / max(x["q_free"], 1e-30) for x in bs]); out["boot_free_over_null"] = dict(mean=float(ratio.mean()), q16=float(np.quantile(ratio, 0.16)), q84=float(np.quantile(ratio, 0.84)))
    return out


def peak_stats(curve):
    """The chi peak (height, w_eff at the peak), the half-rise w_eff (the first point above the midpoint of the base and the peak), the
    chi end level, the tau peak, the binder at the chi peak."""
    chi, w, tau, bind = curve["chi"], curve["w"], curve["tau"], curve["binder"]
    if chi.size < 3:
        return None
    i = int(np.nanargmax(chi)); base_ = float(chi[0]); pk = float(chi[i])
    half = 0.5 * (base_ + pk); j = np.where(chi > half)[0]
    ca = curve["chiabs"]; ia = int(np.nanargmax(ca)); ba = float(ca[0]); pa = float(ca[ia]); ha = 0.5 * (ba + pa); ja = np.where(ca > ha)[0]
    return dict(chi_base=base_, chi_peak=pk, w_at_peak=float(w[i]), step_at_peak=int(curve["step"][i]), chi_end=float(chi[-1]), ratio_peak_over_base=pk / max(base_, 1e-30),
                w_half=float(w[j[0]]) if j.size else None, is_peak=bool(pk > 1.15 * chi[-1] and pk > 1.15 * base_), tau_peak=float(np.nanmax(tau)), w_at_tau_peak=float(w[int(np.nanargmax(tau))]),
                binder_at_peak=float(bind[i]), w_end=float(w[-1]), align_end=float(curve["align"][-1]),
                chiabs_base=ba, chiabs_peak=pa, w_at_chiabs_peak=float(w[ia]), chiabs_end=float(ca[-1]), chiabs_ratio=pa / max(ba, 1e-30), w_half_abs=float(w[ja[0]]) if ja.size else None,
                chiabs_is_peak=bool(pa > 1.15 * ca[-1] and pa > 1.15 * ba), mabs_end=float(curve["mabs"][-1]), mmean_end=float(curve["mmean"][-1]))


def cmd_analyze(a):
    runs = finished_runs(); res = {}; D_chi = {}
    for name, d in runs.items():
        M, cfg = load_run(d)
        dep = base.departures(M, cfg)
        order = sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])
        curves = {b: mode_curve(M, b, cfg["n_v"]) for b in range(K_MODES + 1)}
        curves.update({f"u{i}": u_curve(M, i, cfg["n_v"]) for i in (1, 2, 3)})
        ops = {k: float(M[k][np.isfinite(M[k])][-1]) for k in ("p_net_W", "p_net_pair_mean_W", "recon_loglik_per_spin", "z_h_abs_q50_V", "z_h_over_sigma_median", "z_v_abs_q50_V", "z_v_over_sigma_median", "z_h_abs_q10_V", "sigma_t_h_V", "sigma_t_v_V", "w_abs_mean_S", "M_h_mean_S") if k in M and np.isfinite(M[k]).any()}
        ops_init = {k: float(M[k][np.isfinite(M[k])][0]) for k in ("p_net_W", "recon_loglik_per_spin", "z_h_abs_q50_V") if k in M and np.isfinite(M[k]).any()}
        res[name] = dict(dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], steps=int(M["step"][-1]), departures=dep,
                         order=[b for _, b in order], n_departed=len(order), peaks={str(b): peak_stats(curves[b]) for b in list(range(K_MODES + 1)) + ["u1", "u2", "u3"]}, ops_end=ops, ops_init=ops_init,
                         sv_median_end=float(M["sv_median"][-1]), live_edge_end=float(M["live_edge"][-1]), _curves=curves)
    jdump({k: {kk: vv for kk, vv in v.items() if kk != "_curves"} for k, v in res.items()}, ROOT / "analysis.json")
    # the collapse per dataset, arm and mode
    coll = {}
    groups = {}
    for k, v in res.items():
        groups.setdefault((v["dataset"], v["arm"]), []).append(v)
    for (ds, arm), vs in sorted(groups.items()):
        for b in (1, 2, 3, "u1", "u2", "u3"):
            meta = [dict(N=v["N"], nh=v["nh"], seed=v["seed"], curve=v["_curves"][b]) for v in vs]
            for key in ("chi", "chiabs", "tau"):
                r = collapse_group(meta, key=key, b_mode=b, boot=a.boot)
                if r:
                    coll[f"{ds}_{arm}_mode{b}_{key}"] = dict(dataset=ds, arm=arm, mode=b, key=key, **r)
                    print(ds, arm, "mode", b, key, "null", f"{r['null']['quality_raw']:.4f} (ov {r['null']['overlap']:.2f})", "mf", f"{r['mf']['quality_raw']:.4f} (ov {r['mf']['overlap']:.2f}) wc {r['mf']['wc']:.3f}", "free",
                          f"{r['free']['quality_raw']:.4f} (ov {r['free']['overlap']:.2f}) a {r['free']['a']:.2f} b {r['free']['b']:.2f} wc {r['free']['wc']:.3f}", "mf/null raw", f"{r['mf_over_null_raw']:.2f}")
    # the pooled families (N_v varies with N_h): planted = planted20 + planted80, mnist = mnist7 + mnist14; w_eff is dimensionless so the
    # curves of different N_v are comparable; a pooled curve's N carries its N_v
    fam = {"planted": ("planted20", "planted80"), "mnist": ("mnist7", "mnist14")}
    for fname, members in fam.items():
        for arm in ARMS:
            vs = [v for v in res.values() if v["dataset"] in members and v["arm"] == arm]
            if len({v["dataset"] for v in vs}) < 2:
                continue
            for b in (1, 2, "u1", "u2"):
                meta = [dict(N=v["N"], nh=v["nh"], seed=v["seed"], curve=v["_curves"][b]) for v in vs]
                for key in ("chi", "chiabs", "tau"):
                    r = collapse_group(meta, key=key, b_mode=b, boot=a.boot)
                    if r:
                        coll[f"{fname}_{arm}_mode{b}_{key}"] = dict(dataset=fname, arm=arm, mode=b, key=key, **r)
                        print(fname, arm, "mode", b, key, "null", f"{r['null']['quality_raw']:.4f} (ov {r['null']['overlap']:.2f})", "mf", f"{r['mf']['quality_raw']:.4f} (ov {r['mf']['overlap']:.2f}) wc {r['mf']['wc']:.3f}",
                              "free", f"{r['free']['quality_raw']:.4f} (ov {r['free']['overlap']:.2f}) a {r['free']['a']:.2f} b {r['free']['b']:.2f} wc {r['free']['wc']:.3f}", "mf/null raw", f"{r['mf_over_null_raw']:.2f}")
    jdump(coll, ROOT / "collapse.json")
    # tables: per dataset, arm and N_h, the mean over seeds
    lines = ["# Finite size (analysis.json): mean over seeds; modes m (center of mass), 1, 2, 3", "",
             "| dataset | arm | N_h | N | seeds | departed (of 5) | t_dep m / 1 / 2 / 3 | N_v chi peak u1 / mode 1 (paramagnet 1) | chi peak / base u1 / mode 1 | w_eff at chi peak u1 / 1 / 2 | w_eff half-rise u1 / 1 / 2 | chi end 1 / 2 | tau peak u1 / 1 / 2 | binder at peak u1 | align end 1 / 2 / 3 | p_net end (W) | recon loglik/spin end |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    def mean_of(vals, fmt="{:.3g}"):
        vals = [x for x in vals if x is not None and np.isfinite(x)]
        return fmt.format(np.mean(vals)) if vals else "-"
    g2 = {}
    for k, v in res.items():
        g2.setdefault((v["dataset"], v["arm"], v["nh"]), []).append(v)
    table = {}
    for (ds, arm, nh), vs in sorted(g2.items(), key=lambda kv: (list(DATASETS).index(kv[0][0]), kv[0][1], kv[0][2])):
        pk = lambda b, f: [f(v["peaks"][str(b)]) if v["peaks"][str(b)] else None for v in vs]
        row = dict(N=vs[0]["N"], n=len(vs), departed=float(np.mean([v["n_departed"] for v in vs])),
                   t_dep=[mean_of([v["departures"][str(b)]["step"] for v in vs]) for b in range(4)],
                   chi_peak1=" / ".join(mean_of(pk(b, lambda p: p["chi_peak"])) for b in ("u1", 1)), ratio1=" / ".join(mean_of(pk(b, lambda p: p["ratio_peak_over_base"])) for b in ("u1", 1)),
                   w_peak=[mean_of(pk(b, lambda p: p["w_at_peak"])) for b in ("u1", 1, 2)], w_half=[mean_of(pk(b, lambda p: p["w_half"])) for b in ("u1", 1, 2)],
                   chi_end=[mean_of(pk(b, lambda p: p["chi_end"])) for b in (1, 2)], tau_peak=[mean_of(pk(b, lambda p: p["tau_peak"])) for b in ("u1", 1, 2)],
                   binder=mean_of(pk("u1", lambda p: p["binder_at_peak"])), align=[mean_of(pk(b, lambda p: p["align_end"]), "{:.2f}") for b in (1, 2, 3)],
                   p_net=mean_of([v["ops_end"].get("p_net_W") for v in vs]), recon=mean_of([v["ops_end"].get("recon_loglik_per_spin") for v in vs], "{:.4f}"))
        table[f"{ds}_{arm}_nh{nh}"] = row
        lines.append(f"| {ds} | {arm} | {nh} | {row['N']:.0f} | {row['n']} | {row['departed']:.2f} | {' / '.join(row['t_dep'])} | {row['chi_peak1']} | {row['ratio1']} | {' / '.join(row['w_peak'])} | "
                     f"{' / '.join(row['w_half'])} | {' / '.join(row['chi_end'])} | {' / '.join(row['tau_peak'])} | {row['binder']} | {' / '.join(row['align'])} | {row['p_net']} | {row['recon']} |")
    lines += ["", "# Collapse (collapse.json): quality = Bhattacharjee-Seno mean absolute deviation over the pooled range (smaller is better); null = no rescaling", "",
              "| dataset | arm | mode | quantity (chi = N_v^2 var m, the paramagnet at 1; chiabs = N_v^2 (<m^2> - <|m|>^2)) | sizes N | null quality (overlap) | mean field (a = b = 1/2) w_c | mf quality (overlap) | mf / null | free a, b, w_c | free quality (overlap) | free / null | bootstrap a (16 to 84) | bootstrap w_c (mf) | bootstrap mf/null (16 to 84) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in coll.items():
        ba = r.get("boot_a", {}); bw = r.get("boot_wc_mf", {}); br = r.get("boot_mf_over_null", {})
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['mode']} | {r['key']} | {', '.join(f'{s:.0f}' for s in r['sizes'])} | {r['null']['quality_raw']:.4f} ({r['null']['overlap']:.2f}) | {r['mf']['wc']:.3f} | {r['mf']['quality_raw']:.4f} ({r['mf']['overlap']:.2f}) | {r['mf_over_null_raw']:.2f} | "
                     f"{r['free']['a']:.2f}, {r['free']['b']:.2f}, {r['free']['wc']:.3f} | {r['free']['quality_raw']:.4f} ({r['free']['overlap']:.2f}) | {r['free_over_null_raw']:.2f} | "
                     f"{ba.get('mean', float('nan')):.2f} ({ba.get('q16', float('nan')):.2f} to {ba.get('q84', float('nan')):.2f}) | {bw.get('mean', float('nan')):.3f} +- {bw.get('sd', float('nan')):.3f} | {br.get('mean', float('nan')):.2f} ({br.get('q16', float('nan')):.2f} to {br.get('q84', float('nan')):.2f}) |")
    (ROOT / "tables.md").write_text("\n".join(lines) + "\n"); jdump(table, ROOT / "finite_size.json")
    print("\n".join(lines))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    runs = finished_runs(); coll = jload(ROOT / "collapse.json") if (ROOT / "collapse.json").exists() else {}
    meta = {}
    for name, d in runs.items():
        M, cfg = load_run(d); meta[name] = (M, cfg)
    # per dataset and arm: chi along mode 1 against w_eff for every size (seed-pooled), raw and rescaled (mean field and free)
    fam = {"planted": ("planted20", "planted80"), "mnist": ("mnist7", "mnist14")}
    for ds in list(DATASETS) + list(fam):
        for arm in ARMS:
            members = fam.get(ds, (ds,))
            sel = {k: v for k, v in meta.items() if v[1]["dataset"] in members and v[1]["arm"] == arm}
            if not sel or (ds in fam and len({v[1]["dataset"] for v in sel.values()}) < 2):
                continue
            sizes = sorted({(v[1]["N"], v[1]["nh"], v[1]["dataset"]) for v in sel.values()})
            cmap = plt.get_cmap("viridis")
            fig, ax = plt.subplots(2, 4, figsize=(18, 7.5))
            for rowi, (b, bl, ck) in enumerate((("u1", "u1 (the model's top direction)", "chi"), (1, "data mode 1 (connected chi, |m|)", "chiabs"))):
                key = f"{ds}_{arm}_mode{b}_{ck}"; r = coll.get(key)
                for (Ns, nh, dsn) in sizes:
                    col = cmap((sizes.index((Ns, nh, dsn)) + 0.5) / len(sizes))
                    for k, (M, cfg) in sel.items():
                        if cfg["nh"] != nh or cfg["dataset"] != dsn:
                            continue
                        c = mode_curve(M, b, cfg["n_v"]) if isinstance(b, int) else u_curve(M, int(b[1:]), cfg["n_v"]); N = cfg["N"]
                        lab = (f"N_v {cfg['n_v']} N_h {nh} (N {N:.0f})" if ds in fam else f"N_h {nh} (N {N:.0f})") if cfg["seed"] == 0 else None
                        ax[rowi, 0].plot(c["w"], c[ck], "o-", ms=2.5, lw=0.8, color=col, label=lab)
                        ax[rowi, 3].plot(c["w"], c["tau"], "o-", ms=2.5, lw=0.8, color=col, label=lab)
                        if r:
                            mf, fr = r["mf"], r["free"]
                            ax[rowi, 1].plot((c["w"] - mf["wc"]) * N ** 0.5, c[ck] * N ** -0.5, "o-", ms=2.5, lw=0.8, color=col, label=lab)
                            ax[rowi, 2].plot((c["w"] - fr["wc"]) * N ** fr["a"], c[ck] * N ** -fr["b"], "o-", ms=2.5, lw=0.8, color=col, label=lab)
                ax[rowi, 0].set_xlabel("w_eff along the mode"); ax[rowi, 0].set_ylabel(f"N_v chi along {bl}"); ax[rowi, 0].legend(fontsize=7)
                ax[rowi, 0].axvline(1.0, color="k", ls=":", lw=0.8)
                if r:
                    ax[rowi, 1].set_title(f"mean field: w_c {r['mf']['wc']:.3f}, quality {r['mf'].get('quality_raw', r['mf']['quality']):.3f} (null {r['null'].get('quality_raw', r['null']['quality']):.3f})", fontsize=8)
                    ax[rowi, 1].set_xlabel("(w_eff - w_c) N^(1/2)"); ax[rowi, 1].set_ylabel("N_v chi N^(-1/2)")
                    ax[rowi, 2].set_title(f"free: a {r['free']['a']:.2f} b {r['free']['b']:.2f} w_c {r['free']['wc']:.3f}, quality {r['free']['quality']:.3f}", fontsize=8)
                    ax[rowi, 2].set_xlabel("(w_eff - w_c) N^a"); ax[rowi, 2].set_ylabel("N_v chi N^(-b)")
                ax[rowi, 3].set_xlabel("w_eff along the mode"); ax[rowi, 3].set_ylabel(f"sampler tau along {bl} (sweeps)"); ax[rowi, 3].set_yscale("log")
            fig.suptitle(f"{ds}, {arm}: the susceptibility and the sampler's slowing along the data modes against the effective coupling, every seed"); fig.tight_layout()
            fig.savefig(ROOT / "figures" / f"collapse_{ds}_{arm}.png", dpi=115); plt.close(fig)
    # the size dependence of the peak height, the half-rise w_eff and the tau peak across every dataset
    an = jload(ROOT / "analysis.json")
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    marks = dict(planted20="o", planted80="s", mnist7="^", mnist14="D")
    for arm, ls in (("paper", "-"), ("rbm_pcd", "--")):
        for ds in DATASETS:
            vs = [v for v in an.values() if v["dataset"] == ds and v["arm"] == arm]
            if not vs:
                continue
            Ns = sorted({round(v["N"], 2) for v in vs})
            def agg(f):
                ys = []
                for N in Ns:
                    vals = [f(v) for v in vs if round(v["N"], 2) == N]; vals = [x for x in vals if x is not None and np.isfinite(x)]
                    ys.append(np.mean(vals) if vals else np.nan)
                return ys
            lab = f"{ds} {arm}"
            ax[0].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("chi_peak")), marks[ds], ls=ls, label=lab)
            ax[1].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("w_half")), marks[ds], ls=ls, label=lab)
            ax[2].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("tau_peak")), marks[ds], ls=ls, label=lab)
            ax[3].plot(Ns, agg(lambda v: (v["peaks"]["u1"] or {}).get("ratio_peak_over_base")), marks[ds], ls=ls, label=lab)
    for x, t in zip(ax, ("N_v chi peak along u1", "w_eff at the chi half-rise, u1", "sampler tau peak, u1 (sweeps)", "chi peak / chi base, u1")):
        x.set_xscale("log"); x.set_xlabel("N = sqrt(N_v N_h)"); x.set_ylabel(t)
    ax[0].set_yscale("log"); ax[2].set_yscale("log"); ax[3].set_yscale("log"); ax[1].axhline(1, color="k", ls=":", lw=0.8); ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "size_dependence.png", dpi=120); plt.close(fig)
    # the cascade on one dataset at the largest size: the tracked modes' w_eff and chi over training
    for ds in DATASETS:
        sel = [(k, v) for k, v in meta.items() if v[1]["dataset"] == ds and v[1]["seed"] == 0]
        if not sel:
            continue
        sizes = sorted({v[1]["nh"] for _, v in sel})
        fig, ax = plt.subplots(2, len(sizes) * 2, figsize=(3.4 * len(sizes) * 2, 6.4), squeeze=False)
        c = 0
        for nh in sizes:
            for arm in ARMS:
                it = [(k, v) for k, v in sel if v[1]["nh"] == nh and v[1]["arm"] == arm]
                if not it:
                    c += 1; continue
                M, cfg = it[0][1]; st = M["step"]
                for b, lab in enumerate(["mean", "cov 1", "cov 2", "cov 3", "cov 4 (bulk)"]):
                    ax[0, c].plot(st, M[f"mode{b}_weff"], label=lab, lw=1.1)
                    cv = mode_curve(M, b, cfg["n_v"]); ax[1, c].plot(cv["step"], cv["chi"], "o-", ms=2, lw=0.9, label=lab)
                ax[0, c].axhline(1.0, color="k", ls=":", lw=0.8); ax[0, c].set_title(f"{arm} N_h {nh} (N {cfg['N']:.0f})", fontsize=8); ax[0, c].set_yscale("log")
                ax[1, c].set_yscale("log"); ax[1, c].set_xlabel("update")
                if c == 0:
                    ax[0, c].set_ylabel("w_eff of the mode"); ax[1, c].set_ylabel("N_v chi along the mode (paramagnet 1)"); ax[0, c].legend(fontsize=6)
                c += 1
        fig.suptitle(f"{ds}: the cascade (seed 0)"); fig.tight_layout(); fig.savefig(ROOT / "figures" / f"cascade_{ds}.png", dpi=110); plt.close(fig)
    print("figures written")


# ---------------------------------------------------------------------------------------------------------------------
# Part 4: the comparator on ngspice
# ---------------------------------------------------------------------------------------------------------------------
def strongarm_netlist(vdd, dv, vcm, f_clk, c_load, tstop, tstep, wn=1.0e-6, wp=2.0e-6, l=65e-9, cards=None, with_inverters=True, tran=True, clk_dc=None):
    """The StrongARM latch with the PTM 65 nm cards: tail M0 (clk), input pair M1 M2 (inp, inn), cross-coupled nMOS M3 M4, cross-coupled pMOS
    M5 M6, precharge pMOS M7 M8 (outputs) and M9 M10 (the pair's drains), two output inverters driving c_load each (the switch gates)."""
    from clln_edges.cells.spice_specs import bsim4_card, pmos65_card
    cards = cards or (bsim4_card() + "\n" + pmos65_card())
    T = 1.0 / f_clk
    L = [".title strongarm_ptm65", cards, f"VDD vdd 0 {vdd}", f"VINP inp 0 {vcm + dv / 2:.9g}", f"VINN inn 0 {vcm - dv / 2:.9g}"]
    if tran:
        L.append(f"VCLK clk 0 PULSE(0 {vdd} {0.25 * T:.6g} 20p 20p {0.5 * T - 20e-12:.6g} {T:.6g})")
    else:
        L.append(f"VCLK clk 0 {clk_dc}")
    dn = lambda name, d, g, s: f"M{name} {d} {g} {s} 0 NMOS_65 l={l:g} w={wn:g}"
    dp = lambda name, d, g, s: f"M{name} {d} {g} {s} vdd PMOS_65 l={l:g} w={wp:g}"
    L += [dn("0", "tail", "clk", "0"), dn("1", "p", "inp", "tail"), dn("2", "q", "inn", "tail"), dn("3", "outn", "outp", "p"), dn("4", "outp", "outn", "q"),
          dp("5", "outn", "outp", "vdd"), dp("6", "outp", "outn", "vdd"), dp("7", "outn", "clk", "vdd"), dp("8", "outp", "clk", "vdd"), dp("9", "p", "clk", "vdd"), dp("10", "q", "clk", "vdd")]
    if with_inverters:
        L += [dn("11", "yn", "outp", "0"), dp("12", "yn", "outp", "vdd"), dn("13", "yp", "outn", "0"), dp("14", "yp", "outn", "vdd"), f"CLP yp 0 {c_load:g}", f"CLN yn 0 {c_load:g}"]
    L += [".options gmin=1e-12 abstol=1e-13 vntol=1e-7 reltol=1e-4"]
    if tran:
        L += [".save v(clk) v(outp) v(outn) v(yp) v(yn) i(vdd) i(vinp) i(vinn)", f".tran {tstep:g} {tstop:g}"]
    else:
        L += [".save v(outp) v(outn) v(yp) v(yn) i(vdd)", ".op"]
    L.append(".end")
    return "\n".join(L) + "\n"


def run_tran_vectors(netlist, names):
    from clln_edges.spice.runner import NgspiceRunner
    run = NgspiceRunner(netlist, want_currents=True)
    t0 = time.perf_counter(); run.ng.run(); dt = time.perf_counter() - t0
    plot = run.ng.plot(None, run.ng.last_plot)
    keys = {str(k).lower(): k for k in plot.keys()}
    def vec(name):
        nm = name.lower()
        if nm.startswith("v(") and nm.endswith(")"):
            nm = nm[2:-1]
        elif nm.startswith("i(") and nm.endswith(")"):
            nm = nm[2:-1] + "#branch"
        k = keys.get(nm)
        if k is None:
            raise KeyError(f"{name} ({nm}) not in {list(keys)}")
        return np.asarray(getattr(plot[k], "_data"), dtype=np.float64)
    out = {n: vec(n) for n in names}; out["time"] = vec("time"); out["seconds"] = dt; out["plot"] = str(run.ng.last_plot)
    print("transient plot", out["plot"], "points", out["time"].size, "t_end", out["time"][-1], flush=True)
    try:
        run.ng.exec_command("destroy all")
    except Exception:
        pass
    return out


def cmd_comparator(a):
    """Part 4: the StrongARM comparator with the PTM 65 nm cards at 1 V: the energy per decision, the decision time, the leakage and the
    offset, at the operating points the machine visits (the differential |z| from the runs' z_h_abs quantiles), scaled to the machine's
    spins against the twin network's own dissipation."""
    os.sched_setaffinity(0, {12, 13})
    vdd, vcm, f_clk, c_load = 1.0, 0.5, 1.0e9, 10e-15
    T = 1 / f_clk; tstop = 4 * T; tstep = 1e-12
    out = dict(vdd=vdd, vcm=vcm, f_clk=f_clk, c_load=c_load, widths=dict(wn=1.0e-6, wp=2.0e-6), transistors=dict(latch=11, inverters=4, rail_switches=4, sr_latch_not_simulated=8, per_spin=19),
               rows={})
    # (b) transients at the declared differentials; energy per decision from the rail over one clock period (cycles 2 and 3 averaged)
    for dv in a.dv:
        for sign in (+1, -1):
            net = strongarm_netlist(vdd, sign * dv, vcm, f_clk, c_load, tstop, tstep)
            r = run_tran_vectors(net, ["v(clk)", "v(outp)", "v(outn)", "v(yp)", "v(yn)", "i(vdd)", "i(vinp)", "i(vinn)"])
            tm = r["time"]; i_rail = -r["i(vdd)"]
            def integ(y, t0, t1):
                m = (tm >= t0) & (tm <= t1); return float(np.trapz(y[m], tm[m]))
            E_cycle = [vdd * integ(i_rail, k * T, (k + 1) * T) for k in (1, 2)]
            E_in = [integ(r["i(vinp)"] * (vcm + sign * dv / 2) + r["i(vinn)"] * (vcm - sign * dv / 2), k * T, (k + 1) * T) for k in (1, 2)]
            # decision: the output differential after the clock's rising edge of cycle 2 (t = 1.25 T): time to |yp - yn| > vdd/2, and the sign
            te = 1.25 * T; m = tm >= te; dy = (r["v(yp)"] - r["v(yn)"])[m]; tt = tm[m]
            j = np.where(np.abs(dy) > 0.5 * vdd)[0]
            t_dec = float(tt[j[0]] - te) if j.size else None
            dec = float(np.sign(dy[j[0]])) if j.size else 0.0
            # at the end of the evaluation phase (t = 1.75 T) the decided levels
            k = int(np.argmin(np.abs(tm - 1.74 * T)))
            kp = int(np.argmin(np.abs(tm - 1.24 * T)))
            row = dict(dv_V=sign * dv, E_rail_per_cycle_J=float(np.mean(E_cycle)), E_rail_cycles=E_cycle, E_inputs_per_cycle_J=float(np.mean(E_in)), t_decision_s=t_dec, decision_sign=dec,
                       correct=bool(dec == sign), yp_end=float(r["v(yp)"][k]), yn_end=float(r["v(yn)"][k]), i_rail_peak_A=float(i_rail.max()), seconds=r["seconds"], n_points=int(tm.size),
                       p_static_evaluated_W=float(vdd * i_rail[k]), p_static_precharged_W=float(vdd * i_rail[kp]), t_end=float(tm[-1]))
            out["rows"][f"dv{sign * dv:+.4g}"] = row
            print(json.dumps(row))
    # (a) the leakage: a .op with the clock low (the precharge state)
    from clln_edges.spice.runner import NgspiceRunner
    run = NgspiceRunner(strongarm_netlist(vdd, 0.01, vcm, f_clk, c_load, tstop, tstep, tran=False, clk_dc=0.0), want_currents=True)
    v = run.op(); ivdd = v.get("vdd#branch", v.get("i(vdd)", float("nan")))
    out["static_precharge"] = dict(i_vdd_A=ivdd, p_static_W=abs(ivdd) * vdd, outp=v.get("outp"), outn=v.get("outn"))
    out["static_evaluated_from_transient_W"] = out["rows"]["dv+0.01"]["p_static_evaluated_W"]
    print("static", out["static_precharge"], out["static_evaluated_from_transient_W"])
    # (c) the input-referred offset: the smallest |dv| at which both signs decide correctly, by a sweep
    offs = []
    for dv in (1e-4, 3e-4, 1e-3, 3e-3):
        ok = True
        for sign in (+1, -1):
            net = strongarm_netlist(vdd, sign * dv, vcm, f_clk, c_load, 2 * T, tstep)
            r = run_tran_vectors(net, ["v(yp)", "v(yn)"]); tm = r["time"]
            k = int(np.argmin(np.abs(tm - 1.74 * T))); dec = np.sign(r["v(yp)"][k] - r["v(yn)"][k])
            ok = ok and (dec == sign)
        offs.append(dict(dv=dv, both_correct=bool(ok)))
    out["offset_sweep"] = offs
    out["offset_bound_V"] = next((o["dv"] for o in offs if o["both_correct"]), None)
    # (d) the scaling to the machine: from the runs' operating points (analysis.json) when present
    an = jload(ROOT / "analysis.json") if (ROOT / "analysis.json").exists() else {}
    E10 = out["rows"].get("dv+0.01", {}).get("E_rail_per_cycle_J")
    scal = {}
    for k, v in an.items():
        if v["arm"] != "paper" or v["seed"] != 0:
            continue
        nv, nh = v["n_v"], v["nh"]; ops = v["ops_end"]
        n_dec = 2 * nh + nv
        E_upd = n_dec * E10 if E10 else None
        P_comp = n_dec * (E10 * f_clk if E10 else float("nan")) + (nv + nh) * out["static_precharge"]["p_static_W"]      # one update per clock period: every decision costs E10, every comparator leaks
        p_net = ops.get("p_net_W")
        # the conductance scale at which the network's settle time C / M equals the clock's half period: M* = 2 C f_clk; the scale factor
        # to the run's M_h_mean, and the network's power there (it scales with the conductance)
        C_node = 50e-15; M_star = 2 * C_node * f_clk; Mh = ops.get("M_h_mean_S")
        scal[k] = dict(n_v=nv, n_h=nh, decisions_per_update=n_dec, E_comparators_per_update_J=E_upd, P_comparators_W=P_comp, p_net_W=p_net,
                       ratio_net_over_comparators=(p_net / P_comp) if (p_net and P_comp) else None, M_h_mean_S=Mh, M_star_S=M_star,
                       scale_to_settle=(M_star / Mh) if Mh else None, p_net_at_settle_scale_W=(p_net * M_star / Mh) if (p_net and Mh) else None,
                       ratio_net_over_comparators_at_settle_scale=(p_net * M_star / Mh / P_comp) if (p_net and Mh and P_comp) else None,
                       z_h_abs_q50_V=ops.get("z_h_abs_q50_V"), z_h_abs_q10_V=ops.get("z_h_abs_q10_V"), sigma_t_h_V=ops.get("sigma_t_h_V"))
    out["machine_scaling"] = scal
    jdump(out, ROOT / "comparator.json"); print("wrote", ROOT / "comparator.json")
    # figure: one transient at 10 mV
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        net = strongarm_netlist(vdd, 0.01, vcm, f_clk, c_load, tstop, tstep)
        r = run_tran_vectors(net, ["v(clk)", "v(outp)", "v(outn)", "v(yp)", "v(yn)", "i(vdd)"])
        fig, ax = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True)
        tm = r["time"] * 1e9
        for n in ("v(clk)", "v(outp)", "v(outn)", "v(yp)", "v(yn)"):
            ax[0].plot(tm, r[n], lw=1, label=n)
        ax[0].set_ylabel("V"); ax[0].legend(fontsize=7, ncol=5); ax[0].set_title("StrongARM latch, PTM 65 nm, 1 V, 1 GHz clock, dv +10 mV at 0.5 V common mode, 10 fF loads", fontsize=9)
        ax[1].plot(tm, -r["i(vdd)"] * 1e6, lw=1); ax[1].set_ylabel("rail current (uA)"); ax[1].set_xlabel("ns")
        fig.tight_layout(); (ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "comparator_transient.png", dpi=120); plt.close(fig)
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_collapse_agent",
             task="clln-edges E4 (task clln-e4-rkm-collapse): the finite-size collapse of the binarized Kirchhoff machine's cascade; one small GPU process at a time on cores 14, 15, 30, 31; the comparator's ngspice readings on cores 12, 13",
             proc_pattern="e4_rkm_collapse.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0 if a.zero else int(a.gpu),
                        gpu_note="none" if (a.zero or int(a.gpu) == 0) else "one float64 process (N_v 20 to 196, N_h 10 to 640 bipartite twin network, closed-form relaxation), launch-bound, held by gpu_watch.sh while the pixel-design run slows past 1.3x"),
             granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[],
             marginal_utility="DONE, no processes" if a.zero else "one GPU slot beside the pixel-design run (its 1.3x guard honoured); two CPU cores for ngspice")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=2)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data"); sub.add_parser("declare")
    s = sub.add_parser("bench"); s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    s = sub.add_parser("pilot"); s.add_argument("--dataset", required=True); s.add_argument("--nh", type=int, default=40); s.add_argument("--steps", type=int, default=6000)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--dataset", required=True, choices=list(DATASETS)); s.add_argument("--arm", required=True, choices=list(ARMS))
    s.add_argument("--nh", type=int, required=True); s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int)
    s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true"); s.add_argument("--duty", type=float, default=1.0)
    s = sub.add_parser("queue"); s.add_argument("--datasets", nargs="+", default=list(DATASETS))
    s = sub.add_parser("analyze"); s.add_argument("--boot", type=int, default=100)
    sub.add_parser("figures")
    s = sub.add_parser("comparator"); s.add_argument("--dv", nargs="+", type=float, default=[1e-3, 1e-2, 1e-1])
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=2); s.add_argument("--gpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
