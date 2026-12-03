"""Task clln-e4-rkm-disorder: what the circuit's temperature rule explains of its differences from the RBM (Part A, the temperature-matched
RBM) and what quenched comparator mismatch does to the cascade (Part B); RESEARCH_PLAN.md effort 4 Q4. The smallest extension of the
off-diagonal scout's driver experiments/e4_rkm_offdiag.py (whose machinery, and the Bachtis and collapse scouts' under it, this module
installs under its own root).

Part A. The circuit's binarization as built (clln_edges/rkm.py, linear law, binarized form; `cmd_derive` records and checks it):
  the relaxed hidden voltage z_j = (v0/2) f_j with f_j = (sum_i w_ij s_i + b_j) / M_j, M_j = sum_i |w_ij| + |b_j| + g_leak, s_i = +-1 the
  visible spins: the conductance-weighted average of the visible spins; the comparator reads sign(z_j - t), t ~ N(0, sigma_t^2),
  sigma_t = (v0/2) / sqrt(beta N_v) for the hidden layer and (v0/2) / sqrt(beta N_h) for the visible one (the OTHER layer's size), so
  P(y_j = +) = Phi(sqrt(beta N_v) f_j). At a random init M_j = N_v sigma0 sqrt(2/pi) and the field's scale is sigma0 sqrt(N_v), so the
  field-to-noise ratio of EVERY layer is sqrt(pi beta / 2) = 0.40 at every shape: the paper's 1/sqrt(N_other) noise rule equalizes the
  two layers' temperatures. The plain +-1 RBM at the Bachtis init (one temperature, sigma0 = 0.632 / (sqrt N_v + sqrt N_h)) has the
  hidden field at sqrt(N_v) sigma0 and the visible at sqrt(N_h) sigma0 against the logistic's unit scale: off the diagonal the smaller
  layer is the hotter one (0.21 against 0.42 at (500, 2000)).
  The matched RBM (`rkm.ProbitRBM`, arm `rbm_t`): the circuit's probit conditionals with the per-layer sigma_t kept and the conductance
  normalization FROZEN at its init mean per layer (c_h = N_v sigma0 sqrt(2/pi), c_v = N_h sigma0 sqrt(2/pi); no leak), on the RBM's linear
  field; the circuit's init (sigma0 1e-3), the circuit's product rule on binarized states (dW = 0.5 rate [<v h>_data - <v h>_free] in spin
  units, the circuit's rule on +-v0/2 states), the circuit's sized rate, the circuit's clip. Its init bulk w_eff is the circuit's by
  construction. What it lacks against the circuit: the DYNAMIC conductance normalization (the comparator's scale-free reading of a
  growing W) and the leak; what it has against the plain RBM: the per-layer temperature rule, the probit, the sample-based rule.
Part B. Quenched threshold offsets (`TwinRKM.set_quenched_offsets`): every comparator a fixed t_q ~ N(0, (sigma_q sigma_t)^2) drawn once per
  realization and added to its threshold; arms paper_q<s> (biases trainable) and frozen_q<s> (biases held at zero: `freeze_bias`).

Commands (results under results/e4_rkm_disorder/):
  derive | data | bench | declare | amend | pilot --shape S --arm A | schedule | run --shape S --arm A --seed k --tag ft|full | queue |
  analyze | figures | coord | status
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
from clln_edges import rkm  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_offdiag as O  # noqa: E402

EXP = "e4_rkm_disorder"
ROOT = results_dir(EXP)
OFFDIAG_ROOT = results_dir("e4_rkm_offdiag")
BACHTIS_ROOT = results_dir("e4_rkm_bachtis")
COLLAPSE_ROOT = results_dir("e4_rkm_collapse")
COORD = Path("coord/clln_edges_rkm_disorder_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log

SIGMA_Q = (0.0, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0)      # 0.1 added by amendment 2 (the loss sits under 0.5)


def qtag(q):
    return "q" + ("{:g}".format(q)).replace(".", "p")


SHAPES = {"a": ("planted500", 2000), "b": ("planted2000", 500), "d500": ("planted500", 500), "d1000": ("planted1000", 1000),
          "d2000": ("planted2000", 2000), "m28": ("mnist28", 784)}
SIZES = {"planted500": [500, 2000], "planted2000": [500, 2000], "planted1000": [1000], "mnist28": [784]}
PILOT_STEPS = 2000
PILOT_SCHEDULE = [(2000, 10)]
# the full rows (tag full): the budget per shape; the chi cadence the Bachtis pilots' (every 10 to 2000, 25 to 4000, 50 to 8000, 250 after)
FULL_STEPS = {"a": 5000, "b": 5000, "d500": 20000, "d1000": 20000, "d2000": 5000, "m28": 5000}
FULL_SCHEDULE = [(2000, 10), (4000, 25), (8000, 50)]
PART_B_SIZES = ("d500", "d1000", "d2000")
PART_B_CORE_Q = (0.5, 1.0, 4.0)
PART_B_LATE_Q = (0.25, 0.1, 2.0)

NEW_ARMS = {"rbm_t": dict(model="rbm_t", rule="local")}
for _q in SIGMA_Q:
    NEW_ARMS[f"paper_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False)
    NEW_ARMS[f"frozen_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=True)

_ORIG = {}


def effective_coupling(model, U, k, is_rbm, beta_paper):
    """The off-diagonal and Bachtis scouts' w_eff (`e4_rkm_collapse.effective_coupling`), with the matched RBM's gains
    J = sqrt(2 beta N_v / pi) W / c_h, J' = sqrt(2 beta N_h / pi) W / c_v (the circuit's formula with M frozen at c)."""
    if isinstance(model, rkm.ProbitRBM):
        W = model.W.detach().double()
        J = math.sqrt(2 * beta_paper * model.n_v / math.pi) * W / model.c_h
        Jp = math.sqrt(2 * beta_paper * model.n_h / math.pi) * W / model.c_v
        G = (Jp @ J.T).cpu().numpy()
        return [math.sqrt(max(float(U[:, al] @ G @ U[:, al]), 0.0)) for al in range(k)]
    return _ORIG["effective_coupling"](model, U, k, is_rbm, beta_paper)


def install():
    """Install the off-diagonal driver's machinery (and the Bachtis and collapse drivers' under it), then move the roots, the coordination
    file and the arm table to this task's and patch the effective coupling for the matched RBM (never at import)."""
    if _ORIG:
        return
    O.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, ARMS=dict(C.ARMS), effective_coupling=C.effective_coupling)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD
    C.ARMS.update(NEW_ARMS); C.effective_coupling = effective_coupling


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; C.effective_coupling = _ORIG["effective_coupling"]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    O.restore()


def shape_of(name):
    return SHAPES[name]


def schedule_path():
    return ROOT / "pilots" / "schedule.json"


def rates_path():
    return ROOT / "rates.json"


def get_rates():
    """The circuit's sized rate (the Bachtis rule: 0.1 x the collapse scout's) on every circuit arm and on the matched RBM (its W is in the
    circuit's units); the plain RBM's on rbm_pcd."""
    if rates_path().exists():
        r = jload(rates_path())
        missing = [(name, arm) for name in C.DATASETS for arm, spec in C.ARMS.items() if arm not in r.get(name, {})]
        if not missing:
            return r
        for name, arm in missing:                      # an arm added by amendment after the file was written (amendment 2's sigma_q 0.1)
            r.setdefault(name, {})[arm] = B.RATE_FACTOR * C.SCOUT_RATES["rbm_pcd" if C.ARMS[arm]["model"] == "rbm" else "paper"]
        jdump(r, rates_path()); return r
    r = {}
    for name in C.DATASETS:
        r[name] = {}
        for arm, spec in C.ARMS.items():
            r[name][arm] = B.RATE_FACTOR * C.SCOUT_RATES["rbm_pcd" if spec["model"] == "rbm" else "paper"]
    jdump(dict(r, _rule="0.1 x the collapse scout's sized rates: the circuit's on every circuit arm and on rbm_t (W in the circuit's units), the RBM's on rbm_pcd"), rates_path())
    return r


def run_setting(dataset, nh, arm, tag=""):
    """The Bachtis setting with this shape's and arm's chi schedule and budget (schedule.json key `<dataset>_<arm>_nh<nh>_<tag>`) and the
    plain RBM's init rule; a `full` row takes FULL_STEPS and FULL_SCHEDULE."""
    S = dict(B.SETTING); S["sizes"] = SIZES
    sp = schedule_path()
    if tag == "full":
        shape = [k for k, v in SHAPES.items() if v == (dataset, nh)][0]
        S["chi_schedule"] = list(FULL_SCHEDULE); S["steps"] = S["steps_mnist"] = FULL_STEPS[shape]
    elif tag and sp.exists():
        sch = jload(sp).get(f"{dataset}_{arm}_nh{nh}_{tag}")
        if sch:
            S["chi_schedule"] = [tuple(x) for x in sch["chi_schedule"]]
            if sch.get("budget"):
                S["steps"] = S["steps_mnist"] = int(sch["budget"])
    n_v = C.DATASETS[dataset]["n_v"]
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, nh, dataset, S)
    return S


# ---------------------------------------------------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------------------------------------------------
class Run(B.Run):
    """The Bachtis row with three arms added: rbm_t (the matched RBM), paper_q<s> and frozen_q<s> (the circuit with quenched comparator
    offsets, biases trainable or frozen)."""

    def __init__(self, dataset, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None, duty=1.0):
        self.dataset, self.arm, self.nh, self.seed, self.device = dataset, arm, nh, seed, device
        self.duty = float(duty); self.spec = C.ARMS[arm]; self.setting = setting; self.tag = tag
        self.steps = steps or (setting.get("steps_mnist", setting["steps"]) if C.DATASETS[dataset]["kind"] == "mnist" else setting["steps"]); self.every = every or setting["every"]
        self.id = C.run_id(dataset, arm, nh, seed, tag); self.dir = ROOT / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        D = C.get_data(dataset); self.D = D
        n_v = D["spins"].shape[1]; self.n_v = n_v; self.N = math.sqrt(n_v * nh)
        mean_dir = D["mean"] / np.linalg.norm(D["mean"])
        self.modes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :K_MODES]], 1)
        self.is_probit = self.spec["model"] == "rbm_t"
        self.is_rbm = self.spec["model"] in ("rbm", "rbm_t")
        self.sigma_q = float(self.spec.get("sigma_q", 0.0)); self.freeze_bias = bool(self.spec.get("freeze_bias", False))
        self.half = 1.0 if self.is_rbm else 0.5 * setting["v0"]
        self.gen = torch.Generator(device=device).manual_seed(1000 + seed)
        self.rng = np.random.default_rng(seed)
        self.rate = rates[dataset][arm]
        self.offsets = None
        if self.is_probit:
            self.X = torch.tensor(D["spins"], device=device, dtype=torch.float32)
            self.model = rkm.ProbitRBM(n_v, nh, setting["sigma0"], seed, setting["beta_paper"], device=device); self.batch = setting["batch"]
        elif self.is_rbm:
            self.X = torch.tensor(D["spins"], device=device, dtype=torch.float32)
            self.model = rkm.BinaryRBM(n_v, nh, setting["rbm_sigma0"], seed, device=device); self.batch = setting["rbm_batch"]
        else:
            self.X = torch.tensor(D["spins"] * self.half, device=device, dtype=torch.float64)
            self.model = C.make_rkm(n_v, nh, seed, device, setting); self.batch = setting["batch"]
            if "sigma_q" in self.spec:
                gq = torch.Generator().manual_seed(500000 + 7919 * seed + 17)        # its own stream: the training stream is the control's
                self.offsets = self.model.set_quenched_offsets(self.sigma_q, gq)
        self.W_init = self.model.W.detach().cpu().numpy().copy()
        self.bulk = rkm.bulk_edge_mc(float(self.W_init.std()), n_v, nh)
        idx = self.rng.choice(self.X.shape[0], self.batch, replace=True)
        self.x_free = self.X[idx].clone(); self.y_free = None; self.k = setting["k_pcd"]
        self.op_idx = np.random.default_rng(99 + seed).choice(self.X.shape[0], setting["op_rows"], replace=False)
        self.metrics = []; self.svals = []; self.vecs = []
        self.config = dict(dataset=dataset, arm=arm, spec=self.spec, nh=nh, n_v=n_v, N=self.N, seed=seed, steps=self.steps, every=self.every, rate=self.rate,
                           batch=self.batch, k=self.k, setting=setting, bulk=self.bulk, id=self.id, tag=tag,
                           temperature=getattr(getattr(self.model, "cfg", None), "temperature", None), sigma_q=self.sigma_q, freeze_bias=self.freeze_bias)
        if self.is_probit:
            m = self.model
            self.config.update(probit=dict(c_h=m.c_h, c_v=m.c_v, g_h=m.g_h, g_v=m.g_v, sigma_h_spin=m.sigma_h, sigma_v_spin=m.sigma_v, sigma0=m.sigma0,
                                           weff_init_predicted=math.sqrt(setting["beta_paper"]) * (math.sqrt(n_v) + math.sqrt(nh)) / (n_v * nh) ** 0.25))
        if not self.is_rbm:
            m = self.model
            self.config.update(sigma_t_h_V=m.sigma_t(n_v), sigma_t_v_V=m.sigma_t(nh))
            if self.offsets is not None:
                self.config.update(sigma_q_h_V=self.offsets["sigma_q_h_V"], sigma_q_v_V=self.offsets["sigma_q_v_V"],
                                   offsets_rms_h_V=float(self.offsets["t_q_h"].std()), offsets_rms_v_V=float(self.offsets["t_q_v"].std()))
                np.savez(self.dir / "offsets.npz", t_q_h=self.offsets["t_q_h"].cpu().numpy(), t_q_v=self.offsets["t_q_v"].cpu().numpy())
        jdump(self.config, self.dir / "config.json")

    def update(self):
        m = self.model
        if self.is_probit:
            xb = self.minibatch(); yd = m.sample_h(xb, self.gen)
            self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
            Bn = xb.shape[0]
            dW = 0.5 * self.rate * (xb.T @ yd / Bn - self.x_free.T @ self.y_free / Bn)
            da = 0.5 * self.rate * (xb.mean(0) - self.x_free.mean(0)); db = 0.5 * self.rate * (yd.mean(0) - self.y_free.mean(0))
            m.apply(dW, da, db); return
        if self.is_rbm:
            return super().update()
        xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
        sd = m.pair_stats_from_samples(xb, yd)
        self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
        sf = m.pair_stats_from_samples(self.x_free, self.y_free)
        s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
        dW = -self.rate * s * (sd["d2"] - sf["d2"])
        if self.freeze_bias:
            da = torch.zeros_like(m.a); db = torch.zeros_like(m.b)
        else:
            da = -self.rate * sa * (sd["da2"] - sf["da2"]); db = -self.rate * sb * (sd["db2"] - sf["db2"])
        m.apply(dW, da, db)

    def absorption(self):
        """How much of the quenched offset the machine has absorbed (circuit arms): the shift of the mean relaxed voltage of every comparator
        over op_rows data rows since the init, regressed through the origin on its offset t_q (slope 1 = fully absorbed: the relaxed
        voltage moves with the threshold), the bias's own part b_j (v0/2) / M_j the same way, and the correlation; both layers (the
        visible one after the binarized data hidden state)."""
        m = self.model; x = self.X[self.op_idx]
        gen = torch.Generator(device=self.device).manual_seed(31 + self.seed)
        zh = m.relax_y(x).mean(0)
        yb = m.binarize(m.relax_y(x), m.cfg.n_v, gen, m.t_q_h); zv = m.relax_x(yb).mean(0)
        if not hasattr(self, "_z_init"):
            W, a, b = m.W, m.a, m.b
            m.W = torch.tensor(self.W_init, device=self.device, dtype=m.dtype); m.a = torch.zeros_like(a); m.b = torch.zeros_like(b)
            g0 = torch.Generator(device=self.device).manual_seed(31 + self.seed)
            zh0 = m.relax_y(x).mean(0); yb0 = m.binarize(m.relax_y(x), m.cfg.n_v, g0, m.t_q_h); zv0 = m.relax_x(yb0).mean(0)
            m.W, m.a, m.b = W, a, b
            self._z_init = (zh0, zv0)
        zh0, zv0 = self._z_init
        Mh = m.W.abs().sum(0) + m.b.abs() + m.cfg.g_leak; Mv = m.W.abs().sum(1) + m.a.abs() + m.cfg.g_leak
        bias_h = m.b * m.half / Mh; bias_v = m.a * m.half / Mv

        def slope(d, t):
            d = d.detach().cpu().numpy().astype(float); t = t.detach().cpu().numpy().astype(float)
            tt = float(t @ t)
            if tt <= 0:
                return float("nan"), float("nan")
            c = float(np.corrcoef(d, t)[0, 1]) if d.std() > 0 else 0.0
            return float(d @ t / tt), c
        out = {}
        if m.t_q_h is not None and float(m.t_q_h.abs().max()) > 0:
            out["absorb_h_total"], out["absorb_h_corr"] = slope(zh - zh0, m.t_q_h); out["absorb_h_bias"], _ = slope(bias_h, m.t_q_h)
            out["absorb_v_total"], out["absorb_v_corr"] = slope(zv - zv0, m.t_q_v); out["absorb_v_bias"], _ = slope(bias_v, m.t_q_v)
            out["pinned_h_frac"] = float((m.t_q_h.abs() > zh.abs() + 2 * m.sigma_t(m.cfg.n_v)).float().mean())
        out["bias_h_rms_V"] = float(bias_h.std()); out["bias_v_rms_V"] = float(bias_v.std())
        out["b_absmax_S"] = float(m.b.abs().max()); out["a_absmax_S"] = float(m.a.abs().max())
        return out

    def operating_points(self):
        if self.is_probit:
            m = self.model; x = self.X[self.op_idx]
            gen = torch.Generator(device=self.device).manual_seed(31 + self.seed)
            u = m.field_h(x); y = m.sample_h(x, gen); v = m.field_v(y)
            rec = m.phi(v * torch.sign(x)).clamp_min(1e-12).log().mean()
            return dict(z_h_abs_mean=float((u * m.sigma_h).abs().mean()), z_h_over_sigma_median=float(u.abs().median()), z_v_over_sigma_median=float(v.abs().median()),
                        recon_loglik_per_spin=float(rec), p_net_W=float("nan"), p_net_pair_mean_W=float("nan"), w_abs_mean_S=float(m.W.abs().mean()),
                        M_h_mean_S=float(m.W.abs().sum(0).mean() + m.b.abs().mean()))
        if self.is_rbm:
            return super().operating_points()
        m = self.model
        if m.t_q_v is None:
            row = super().operating_points()
        else:
            x = self.X[self.op_idx]
            gen = torch.Generator(device=self.device).manual_seed(31 + self.seed)
            sig_h = m.sigma_t(m.cfg.n_v); sig_v = m.sigma_t(m.cfg.n_h)
            zh = m.relax_y(x); yb = m.binarize(zh, m.cfg.n_v, gen, m.t_q_h); zv = m.relax_x(yb)
            normal = torch.distributions.Normal(0.0, 1.0)
            rec = normal.cdf(((zv - m.t_q_v[None]) * torch.sign(x)) / sig_v).clamp_min(1e-12).log().mean()       # the comparator with its offset
            wa = m.W.abs()
            P = 2 * ((x * x) @ wa.sum(1) + (yb * yb) @ wa.sum(0) - 2 * ((x @ m.W) * yb).sum(1))
            sa, sb = m.sgn(m.a), m.sgn(m.b)
            P = P + (2 * m.a.abs()[None] * (x - (sa * m.half)[None]) ** 2).sum(1) + (2 * m.b.abs()[None] * (yb - (sb * m.half)[None]) ** 2).sum(1)
            P = P + 2 * m.cfg.g_leak * ((x * x).sum(1) + (yb * yb).sum(1))
            row = dict(z_h_abs_mean=float(zh.abs().mean()), z_h_over_sigma_median=float((zh.abs() / sig_h).median()), z_h_abs_q10_V=float(zh.abs().quantile(0.1)),
                       z_h_abs_q50_V=float(zh.abs().median()), z_v_abs_q50_V=float(zv.abs().median()), z_v_over_sigma_median=float((zv.abs() / sig_v).median()),
                       sigma_t_h_V=sig_h, sigma_t_v_V=sig_v, recon_loglik_per_spin=float(rec), p_net_W=float(P.mean()),
                       p_net_pair_mean_W=float(P.mean() / (m.cfg.n_v * m.cfg.n_h)), w_abs_mean_S=float(wa.mean()), M_h_mean_S=float((wa.sum(0) + m.b.abs()).mean()))
        row.update(self.absorption())
        return row

    def save(self):
        super().save()
        if not self.is_rbm:
            jdump(dict(step=int(self.metrics[-1]["step"]) if self.metrics else 0, **self.absorption()), self.dir / "absorption.json")


def make_run(shape, arm, seed, steps=None, tag="", every=None, setting=None):
    ds, nh = shape_of(shape)
    S = setting or run_setting(ds, nh, arm, tag=tag)
    return Run(ds, arm, nh, seed, "cpu", S, get_rates(), steps=steps, tag=tag, every=every)


# ---------------------------------------------------------------------------------------------------------------------
# Part A's derivation and its numerical check
# ---------------------------------------------------------------------------------------------------------------------
def derivation_check(n_v=12, n_h=9, beta=0.1, sigma0=1e-3, n_draws=200000, seed=3):
    """The binarization as built against the closed form on one small network: P(y_j = +) over n_draws comparator draws at a fixed visible
    state against Phi(sqrt(beta N_v) f_j); sigma_t against (v0/2)/sqrt(beta N_other); the matched RBM's P(h = +) at the circuit's init W
    against the circuit's (the difference is M_j against its mean c_h); the init bulk w_eff of the circuit and the matched RBM against the
    closed form over random draws; the plain RBM's and the circuit's per-layer field-to-noise ratios at the init on the Part A shapes."""
    S = dict(C.SETTING); S["beta_paper"] = beta; S["sigma0"] = sigma0
    m = C.make_rkm(n_v, n_h, seed, "cpu", S)
    g = torch.Generator().manual_seed(11)
    m.b = (torch.randn(n_h, generator=g, dtype=torch.float64) * 3e-4)        # a nonzero bias so M_j carries |b_j|
    x = torch.where(torch.rand(1, n_v, generator=g) < 0.5, m.half, -m.half).double()
    M = m.W.abs().sum(0) + m.b.abs() + m.cfg.g_leak
    f = (x @ m.W + (m.b * m.half)[None]) / M[None] / m.half                  # the normalized field, units of v0/2
    z = m.relax_y(x)
    assert torch.allclose(z, f * m.half, atol=1e-12)
    p_closed = 0.5 * (1 + torch.erf(math.sqrt(beta * n_v) * f / math.sqrt(2)))
    gen = torch.Generator().manual_seed(5)
    cnt = torch.zeros(n_h, dtype=torch.float64)
    for _ in range(n_draws // 1000):
        y = m.binarize(z.expand(1000, -1), n_v, gen)
        cnt += (y > 0).double().sum(0)
    p_emp = cnt / (1000 * (n_draws // 1000))
    se = (p_closed * (1 - p_closed) / (1000 * (n_draws // 1000))).sqrt()
    # the matched RBM at the circuit's init W (the same seed draws the same W: ProbitRBM uses the same generator and sigma0)
    pr = rkm.ProbitRBM(n_v, n_h, sigma0, seed, beta, dtype=torch.float64)
    assert torch.allclose(pr.W, m.W)
    pr.b = m.b.clone()
    p_probit = pr.phi(pr.field_h(x / m.half))
    # init bulk w_eff over random draws (the formula and the two machines)
    rows = []
    for nv, nh in ((500, 500), (500, 2000), (2000, 500)):
        vals_c, vals_p = [], []
        for s in range(5):
            mm = C.make_rkm(nv, nh, s, "cpu", S); W = mm.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W)
            vals_c.append(C.effective_coupling(mm, U, 1, False, beta)[0])
            pp = rkm.ProbitRBM(nv, nh, sigma0, s, beta); vals_p.append(effective_coupling(pp, U, 1, True, beta)[0])
        pred = math.sqrt(beta) * (math.sqrt(nv) + math.sqrt(nh)) / (nv * nh) ** 0.25
        sig_rbm = B.BULK_WEFF_INIT / (math.sqrt(nv) + math.sqrt(nh))
        rows.append(dict(n_v=nv, nh=nh, weff_init_formula=pred, weff_init_circuit=float(np.mean(vals_c)), weff_init_probit=float(np.mean(vals_p)),
                         field_over_noise_circuit_both_layers=math.sqrt(math.pi * beta / 2),
                         field_over_noise_rbm_hidden=math.sqrt(nv) * sig_rbm, field_over_noise_rbm_visible=math.sqrt(nh) * sig_rbm,
                         sigma_t_h_V=0.5 / math.sqrt(beta * nv), sigma_t_v_V=0.5 / math.sqrt(beta * nh)))
    return dict(n_v=n_v, n_h=n_h, beta=beta, n_draws=n_draws, sigma_t_h_V=m.sigma_t(n_v), sigma_t_h_formula=0.5 / math.sqrt(beta * n_v),
                sigma_t_v_V=m.sigma_t(n_h), sigma_t_v_formula=0.5 / math.sqrt(beta * n_h),
                p_closed=p_closed[0].tolist(), p_empirical=p_emp.tolist(), max_abs_dev=float((p_emp - p_closed[0]).abs().max()),
                max_dev_in_se=float(((p_emp - p_closed[0]).abs() / se[0].clamp_min(1e-9)).max()),
                p_probit_at_init=p_probit[0].tolist(), max_abs_dev_probit_vs_circuit=float((p_probit[0] - p_closed[0]).abs().max()),
                M_over_c_h=(M / pr.c_h).tolist(), shapes=rows)


DERIVATION = """# The circuit's binarization as built (clln_edges/rkm.py, linear law, binarized form), task clln-e4-rkm-disorder Part A

Notation: v0 = 1 V, spin amplitude v0/2; x_i = +-v0/2 the visible node voltages (centered), s_i = x_i / (v0/2) = +-1 the visible spins;
w_ij the signed coupling conductance (S), b_j the hidden bias conductance (a pair of edges to the rails), g_l the leak to ground.

1. The relaxed hidden voltage (`TwinRKM.relax_y` = `_linear_cond` mean): the one-dimensional energy of hidden node j given x is
   E_j(y) = M_j y^2 - 2 c_j y + const with M_j = sum_i |w_ij| + |b_j| + g_l and c_j = sum_i w_ij x_i + b_j v0/2, so its KCL minimum is
       z_j = c_j / M_j = (v0/2) f_j,    f_j = (sum_i w_ij s_i + b_j) / (sum_i |w_ij| + |b_j| + g_l):
   the conductance-weighted average of the visible spins (and of the rail spin +1 through the bias), |f_j| <= 1 up to the leak.
2. The comparator (`TwinRKM.binarize`): y_j = +v0/2 if z_j - t_j >= 0 else -v0/2, t_j ~ N(0, sigma_t^2) drawn fresh at every half step,
       sigma_t = (v0/2) / sqrt(beta N_other)     (hidden layer: N_other = N_v; visible layer: N_other = N_h; beta = 0.1),
   so   P(y_j = +v0/2 | x) = Phi( z_j / sigma_t ) = Phi( sqrt(beta N_v) f_j ),   P(x_i = +v0/2 | y) = Phi( sqrt(beta N_h) f_i ),
   with f_i = (sum_j w_ij s^h_j + a_i) / (sum_j |w_ij| + |a_i| + g_l). The conditional is scale-free in W (a global conductance scaling leaves
   f unchanged), the paper's eq. 14 / 16 (checked numerically in derivation_check.json: P(y = +) over 2e5 comparator draws against the
   closed form, and sigma_t against the formula).
3. The per-layer temperature. At a random init (w ~ N(0, sigma0^2)) M_j = N_v sigma0 sqrt(2/pi) and sum_i w_ij s_i has standard deviation
   sigma0 sqrt(N_v), so the relaxed voltage's scale is (v0/2) sqrt(pi/2) / sqrt(N_v) and its ratio to the threshold noise is
       z_rms / sigma_t = sqrt(pi beta / 2) = 0.396   for the hidden layer, and the same for the visible layer, at EVERY (N_v, N_h):
   the 1/sqrt(N_other) noise rule gives both layers the same effective temperature. The plain +-1 RBM at the Bachtis init
   (p(h = +) = sigmoid(2 h), h = W v + b, sigma0_rbm = 0.632 / (sqrt N_v + sqrt N_h)) has field-to-noise sqrt(N_v) sigma0_rbm on the hidden
   layer and sqrt(N_h) sigma0_rbm on the visible one: equal on the diagonal (0.316) and unequal off it (0.21 hidden against 0.42 visible at
   (500, 2000); the reverse at (2000, 500)): one temperature, two layer sizes, the smaller layer the hotter.
4. The matched RBM (`rkm.ProbitRBM`): the circuit's conditionals with M_j and M_i frozen at their init means and no leak,
       P(h_j = +1 | v) = Phi( sqrt(beta N_v) (v W + b)_j / c_h ),  c_h = N_v sigma0 sqrt(2/pi);   P(v_i = +1 | h) = Phi( sqrt(beta N_h) (W h + a)_i / c_v ),  c_v = N_h sigma0 sqrt(2/pi),
   W in the circuit's units with the circuit's init N(0, sigma0^2), sigma0 = 1e-3, the circuit's product rule on binarized states
   (the circuit's delta w = -gamma s [<d^2>_data - <d^2>_free] on +-v0/2 states equals 0.5 gamma [<s s^h>_data - <s s^h>_free] in spin units;
   the bias rule the same with the rail spin), the circuit's sized rate and clip. Its linearized gains are J = sqrt(2 beta N_v / pi) W / c_h and
   J' = sqrt(2 beta N_h / pi) W / c_v (the circuit's with M -> c), so its init bulk w_eff is the circuit's,
   sqrt(beta) (sqrt N_v + sqrt N_h) / (N_v N_h)^(1/4) (0.632 at N_h = N_v, 0.671 at (500, 2000) and (2000, 500)), with no init rule to tune.
   What it keeps of the circuit: the per-layer temperature rule, the probit, the init, the rule, the rate. What it drops: the DYNAMIC
   conductance normalization (as W grows along the learned modes M_j grows with it and the comparator's gain on every direction falls:
   a self-limiting feedback the RBM has no analogue of) and the leak (g_l / M = 2.5e-4 at N_v 500: negligible).
5. Reading rule (declared.json): if the matched RBM reproduces the circuit's off-diagonal ratio, hidden-chi exponents and ladder, the
   temperature rule is the whole difference; if it stays at the plain RBM's numbers, the residual is the dynamic conductance normalization
   (the one ingredient left out), with the probit against the logistic read on the diagonal ladder where the matched RBM and the plain
   RBM differ in nothing else.
"""


def cmd_derive(a):
    (ROOT).mkdir(parents=True, exist_ok=True)
    (ROOT / "derivation.md").write_text(DERIVATION)
    chk = derivation_check()
    jdump(chk, ROOT / "derivation_check.json")
    print(json.dumps({k: v for k, v in chk.items() if k not in ("p_closed", "p_empirical", "p_probit_at_init", "M_over_c_h")}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# data, bench
# ---------------------------------------------------------------------------------------------------------------------
def cmd_data(a):
    rep = {}
    for name in ("planted500", "planted1000", "planted2000", "mnist28"):
        D = C.get_data(name); S = D["spins"]; n_v = S.shape[1]; ce = D["cov_eig"]
        rep[name] = dict(n_samples=int(S.shape[0]), n_v=int(n_v), frac_on=float((S > 0).mean()), cov_eig_top4=ce[:4].tolist(), cov_eig_median=float(np.median(ce)))
        print(name, json.dumps(rep[name]))
    bach = jload(BACHTIS_ROOT / "data" / "data_report.json") if (BACHTIS_ROOT / "data" / "data_report.json").exists() else {}
    rep["_check"] = {n: dict(bachtis_top3=bach[n]["cov_eig_top8"][:3], here_top3=rep[n]["cov_eig_top4"][:3]) for n in rep if n in bach}
    jdump(rep, ROOT / "data" / "data_report.json")


def cmd_bench(a):
    out = jload(ROOT / "bench.json") if (ROOT / "bench.json").exists() else {}
    for shape in a.shapes:
        ds, nh = shape_of(shape)
        for arm in a.arms:
            S = dict(run_setting(ds, nh, arm)); S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
            t = time.time(); r = Run(ds, arm, nh, 0, "cpu", S, get_rates(), steps=100, tag="bench", every=10 ** 9); t_init = time.time() - t
            r.t0 = time.time(); t = time.time()
            for _ in range(a.n_upd):
                r.update()
            t_upd = (time.time() - t) / a.n_upd
            W = r.model.W.detach().cpu().numpy(); t = time.time(); U, Sv, Vt = rkm.svd_np(W); t_svd = time.time() - t
            t = time.time(); r.checkpoint(0); t_ckpt = time.time() - t
            kk = min(K_MODES + 2, len(Sv)); t = time.time(); r.chi_and_tau(U, kk, V=Vt.T); t_chi = time.time() - t
            t = time.time(); r.operating_points(); t_ops = time.time() - t
            t_svd_ckpt = max(t_ckpt - t_chi - t_ops, 0.0)
            n_ckpt = O.n_chi_checkpoints(PILOT_SCHEDULE)
            row = dict(n_v=r.n_v, nh=nh, N=r.N, t_init_s=t_init, t_update_s=t_upd, t_svd_s=t_svd, t_checkpoint_s=t_ckpt, t_svd_checkpoint_s=t_svd_ckpt, t_chi_s=t_chi, t_ops_s=t_ops,
                       est_pilot_h=(PILOT_STEPS * t_upd + n_ckpt * (t_svd_ckpt + t_chi + t_ops)) / 3600,
                       est_ft_row_h=(1440 * t_upd + 204 * (t_svd_ckpt + t_chi + t_ops)) / 3600,
                       est_full_h=(FULL_STEPS[shape] * t_upd + (O.n_chi_checkpoints(FULL_SCHEDULE[:1]) + 80 + 80 + max(FULL_STEPS[shape] - 8000, 0) // 250) * (t_svd_ckpt + t_chi + t_ops)) / 3600,
                       load_at_bench=float(open("/proc/loadavg").read().split()[0]))
            out[f"{ds}_{arm}_nh{nh}"] = row
            print(shape, ds, arm, nh, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
            jdump(out, ROOT / "bench.json")


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    rates = get_rates()
    sig = {f"N{n}": dict(sigma_t_V=0.5 / math.sqrt(0.1 * n), sigma_q_mV={qtag(q): 1000 * q * 0.5 / math.sqrt(0.1 * n) for q in SIGMA_Q}) for n in (500, 784, 1000, 2000)}
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-disorder",
        base="the off-diagonal scout's declaration results/e4_rkm_offdiag/declared.json (branch clln-e4-rkm-offdiag, ee057b3a) and under it the Bachtis scout's, for every clause not restated here: the machines, the rate (0.1 x the collapse scout's sized rates), the observables, the first-transition estimator (first_window / peak_first with the under-resolved flag, amendment 3 of the off-diagonal scout), the ft schedule rule (ft_schedule_from_pilot), the two-parameter size law and the direct ratio",
        question=dict(A="does the circuit's per-layer temperature rule (sigma_t = (v0/2)/sqrt(beta N_other), equal layer temperatures at any shape) account for its measured differences from the plain RBM: the off-diagonal ratio 1.64 against 1.34, the hidden-chi exponents N_v^-0.11 N_h^0.62 against N_v^0.19 N_h^0.25, the ordered level climbing with N_h",
                      B="what a fixed per-comparator threshold offset (quenched mismatch) does to the cascade, with and without bias learning, and the sigma_q at which the first transition is lost"),
        derivation="derivation.md (the binarization as built, the per-layer temperature, the matched RBM); derivation_check.json (the numerical check on a 12 x 9 network and the init bulk w_eff on the Part A shapes)",
        shapes={k: dict(dataset=v[0], n_v=C.DATASETS[v[0]]["n_v"], nh=v[1], N=math.sqrt(C.DATASETS[v[0]]["n_v"] * v[1])) for k, v in SHAPES.items()},
        data="the Bachtis and off-diagonal scouts' sets, regenerated under this root by the same generators and seeds (planted500 / 1000 / 2000: fixed per-pixel strengths c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows, seed 0; mnist28: the Bachtis scout's 6000-image class-balanced binarized 28x28 set, threshold 0.5, DATA_SEED 4242), spectra checked against the Bachtis data report (data/data_report.json)",
        machines=dict(
            paper="the binarized Kirchhoff machine exactly as the scouts ran it (beta 0.1, PCD-1, minibatch 64, init N(0, 1e-3 S), v0 1 V, leak 1e-4 S, clip 8e-3 S, biases trainable)",
            rbm_pcd="the +-1 RBM control exactly as the scouts ran it (its rows are read from the scouts' records, not re-run)",
            rbm_t="the matched RBM, rkm.ProbitRBM: the circuit's probit conditionals P(h = +) = Phi(sqrt(beta N_v) (v W + b) / c_h), P(v = +) = Phi(sqrt(beta N_h) (W h + a) / c_v) with c_h = N_v sigma0 sqrt(2/pi), c_v = N_h sigma0 sqrt(2/pi) (the conductance normalization frozen at its init mean, no leak), the circuit's init N(0, 1e-3), rule (0.5 rate [<v h>_data - <v h>_free] on binarized states, the biases the same), rate (the circuit's 1.275e-6) and clip (8e-3); float32; its init bulk w_eff is the circuit's by construction (derivation_check.json)",
            paper_q="the circuit with a fixed offset t_q ~ N(0, (sigma_q sigma_t)^2) on every comparator (hidden: sigma_t = (v0/2)/sqrt(beta N_v); visible: (v0/2)/sqrt(beta N_h)), drawn once per realization from its own stream (seed 500000 + 7919 seed + 17, so the training stream is the control's) and added to the annealed threshold; biases trainable",
            frozen_q="the same with the biases held at zero (no bias update: the pure random field)"),
        sigma_q=dict(values=list(SIGMA_Q), unit="the annealed noise sigma_t of that layer", millivolts_at_v0_1V=sig,
                     comparator="results/e4_rkm_collapse/comparator.json: the StrongARM latch at 65 nm (PTM cards, 1 V, input pair W 1 um L 65 nm, pMOS 2 um) decides a 1 mV input correctly on the nominal (mismatch-free) netlist; its Pelgrom input-referred offset at these widths: sigma_Vt = A_VT / sqrt(W L) = 3.5 mV um / sqrt(1 um x 0.065 um) = 13.7 mV per device, the pair's offset sqrt(2) x 13.7 = 19 mV (A_VT 3.5 mV um, the figure this programme uses for 65 nm, results/pixel_widths/summary.md; load and tail mismatch add to it), so the latch sits at 1.2 (N 2000) to 0.9 (N 500) sigma_t without trimming"),
        part_a=dict(
            rows="rbm_t: one pilot per shape at seed 0 (2000 updates, SVD every 10, chi every 10; counted as a realization), ft rows (the pilot's window, the dense cadence through the rise, ft_schedule_from_pilot) seeds 1 to 3 on the off-diagonal shapes a (500, 2000) and b (2000, 500) (four dense realizations each) and seeds 1, 2 on the ladder d500, d1000, d2000 (three each); one full row per shape at seed 0 (tag full: 5000 updates on a, b and d2000, 20000 on d500 and d1000; chi every 10 to 2000, 25 to 4000, 50 to 8000, 250 after) for the ordered level; the circuit's and the plain RBM's full rows on the off-diagonal shapes a and b (5000 updates, the same cadence) for the ordered level beside their ladder full rows from the Bachtis scout",
            observables=["the first-transition peak (the Bachtis estimator), its width in w_eff, w_eff at the peak, the hidden chi^h, tau, the connected chiabs, per shape (the circuit's and the plain RBM's from results/e4_rkm_offdiag/first_transition.json and results/e4_rkm_bachtis/first_transition.json)",
                         "the direct off-diagonal ratio chi_peak(2000, 500) / chi_peak(500, 2000) with its standard error; the two-parameter law of chi_peak and of chi^h_peak over the matched RBM's realizations",
                         "the ordered level at the end of a full row: chi along the data's covariance mode 1 (N_v-normalized) over the data's own chi (end_over_data), the alignment of u1 and |m| along u1 at the end, read at the common step 5000 on every shape and machine, and at the row's end"],
            predictions=dict(
                if_temperature_rule_is_whole_difference=dict(ratio_b_over_a=1.64, ratio_band=[1.5, 1.8], hidden_exponents=dict(alpha_nv=-0.1, beta_nh=0.6), peak_a_500_2000=19.1, peak_b_2000_500=31.4, ladder=[14.1, 23.4, 34.9],
                                                            ordered_level="climbing with N_h at fixed N_v (the circuit's: at N_v 500 the level at N_h 2000 above the level at N_h 500; at N_v 2000 the level at N_h 500 under the level at N_h 2000)"),
                if_matched_rbm_stays_at_plain_rbm=dict(ratio_b_over_a=1.34, ratio_band=[1.25, 1.45], hidden_exponents=dict(alpha_nv=0.19, beta_nh=0.25), peak_a_500_2000=19.2, peak_b_2000_500=25.9, ladder=[15.1, 22.2, 32.7],
                                                       residual="the dynamic conductance normalization (the comparator reads W scale-free, so a growing W lowers the gain on every direction), the leak (2.5e-4 of M at N_v 500: excluded as negligible by the derivation), the probit against the logistic (read on the ladder, where rbm_t and rbm_pcd differ in nothing else at the same w_eff gain)"),
                decision="the matched RBM's ratio against its standard error: inside 1.5 to 1.8 and the hidden fit's beta_nh above 0.45 with alpha_nv under 0.05 is 'the temperature rule is the whole difference'; inside 1.25 to 1.45 with beta_nh under 0.35 is 'the circuit carries something beyond it'; elsewhere a partial account, quantified by where the ratio and the exponents sit between the two machines' values",
                own_expectation="from the derivation: the matched RBM has the circuit's equal layer temperatures at the init but not the dynamic normalization, so it should move toward the circuit's off-diagonal asymmetry (ratio above 1.34) while its ladder reads the plain RBM's (the probit's tail against the logistic's is a few percent at the first transition); the hidden-chi asymmetry (each layer following its own size) is the quantity most likely to need the dynamic normalization, since it is the layer's own M that sets how sharply that layer reads a growing W")),
        part_b=dict(
            rows="circuit arms paper_q<s> and frozen_q<s> at sigma_q 0.25, 0.5, 1, 2, 4 (and frozen_q0, the bias-frozen control at no offset; the paper_q0 control is the Bachtis scout's planted ladder rows) on d500, d1000, d2000: seed 0 a pilot-length row (2000 updates, SVD and chi every 10; it sets the ft schedule of its configuration and carries the cascade's later modes, the ordered level, the reconstruction proxy and the absorption at its end; the N 2000 rows first at seed 0 only, to bound the cost), seeds 1 and 2 ft rows (when the seed-0 row shows no first-transition peak the configuration's ft rows run as pilot-length rows, so a lost transition is read on three seeds); a full row (20000 updates) at seed 0 on d500 only (the whole cascade at one size, 0.15 h each); mnist28 (784, 784) at sigma_q 0, 1, 4 in both arms, three realizations (seed 0 pilot-length, seeds 1, 2 ft)",
            observables=["the first-transition peak, width (w_eff), w_eff and step at the peak against N at each sigma_q and arm; present when the Bachtis estimator finds a peak at least 3x its base inside the window (first_window's rise criterion) with u1 on the mean, lost otherwise",
                         "the departures of the mean and the covariance modes (step, order; delayed, lost or reordered against the control)",
                         "the ordered level (chi along covariance mode 1 over the data's at the end, |m| along u1), the reconstruction proxy (the comparator's log-likelihood of the data spins with its offset, recon_loglik_per_spin) at the end of the seed-0 row",
                         "the absorption at every chi checkpoint and at the end (absorption.json): the shift of each comparator's mean relaxed voltage since the init regressed on its offset (slope 1 = absorbed), the bias's own part b_j (v0/2)/M_j the same way, both layers; the fraction of hidden comparators pinned (|t_q| above |z| + 2 sigma_t)"],
            predictions=dict(
                brief=dict(frozen="random-field smearing: the peak's growth with N stops and the width no longer narrows once sigma_q reaches about one sigma_t; the cascade's later modes are lost first",
                           trainable="the transition delayed in updates and then recovered, the biases absorbing most of the offset, the cascade surviving to a larger sigma_q than in the frozen arm",
                           hardware="the sigma_q at which the first transition is lost in each arm, in sigma_t and in millivolts, is the number the report states"),
                numbers=dict(peak_growth_stops_at_sigma_q=1.0, criterion="at that sigma_q the N 2000 peak is not above the N 1000 peak by more than the realization spread (log sd about 0.07) and the width at N 2000 is not under the N 1000 width",
                             lost_at_sigma_q=dict(frozen=2.0, trainable=4.0), criterion_lost="no realization of the configuration shows a peak at least 3x its base inside the window",
                             later_modes="at sigma_q 1 the second covariance mode's departure (1530 updates at N 2000 in the control) is delayed by more than 2x or absent within 2000 updates while the mean's is within 1.3x",
                             absorbed_fraction_trainable=0.5, absorbed_fraction_frozen=0.0),
                own_expectation="from the circuit as built the bias cannot absorb a one-sigma_t offset: cancelling t_q = sigma_t needs b_j = M_j / sqrt(beta N_v) (0.08 S at N 1000 against the clip 8e-3 S), and the bias rate moves b_j by at most 1.3e-3 S in 2000 updates (a shift of 8e-4 V against sigma_t 0.05 V, 1.6 percent): the learned biases absorb a few percent at most, the two arms differ little, and any absorption beyond that runs through the couplings (a comparator pinned by its offset is a constant node, so its couplings act as biases on the other layer: absorb_*_total against absorb_*_bias separates the two); the random field pins a fraction of comparators (P(|t_q| > z_rms + 2 sigma_t) about 0.05 at sigma_q 1, 0.5 at sigma_q 4), which removes their fluctuations from chi along u1 and lowers the peak monotonically with sigma_q on both arms")),
        compute=dict(lanes="CPU only, single-thread torch (OMP and torch threads 1) on logical cores 15, 4 and 6 at most (one lane at the start; the N 2000 and mnist28 rows one lane each; no row above N 2000); the ngspice release replica on 9-11 / 25-27 the first claim, the effort 2 round and its readings pool outrank this scout",
                     pace_rule="read pace.sh 0.5 every 30 min (read-only), exclude a seed whose latest step is older than 20 min, judge the MEDIAN of the current seeds; add a lane only after a full hour of medians under 9.3 s per sample; hold the lane added last (SIGSTOP by pid) on two consecutive medians over 10.5, release on two under 9.5; every read and action in pace_log.txt",
                     budget="about 1.5 days at the lane budget; costs per row in bench.json; the plan's lane-hours in plan.json",
                     order=["Part A: the rbm_t pilots (a, b, d500, d1000, d2000), their ft rows, the full rows (rbm_t on every shape; paper and rbm_pcd on a and b)",
                            "Part B core: d2000 seed 0 at sigma_q 0.5, 1, 4 (paper and frozen) and frozen_q0; d500 and d1000 seed 0 at the same; the d500 full rows; then seeds 1 (second realizations) at every size",
                            "Part B third realizations (seed 2) at the core sigma_q", "mnist28 at sigma_q 0, 1, 4 (seed 0, then seeds 1, 2)", "Part B at sigma_q 0.25 and 2 (seed 0, then seeds 1, 2)"],
                     cut_order=["Part B's sigma_q 0.25 and 2", "the mnist28 rows", "Part B's third realizations"]),
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def cmd_pilot(a):
    ds, nh = shape_of(a.shape)
    steps = a.steps or PILOT_STEPS
    sched = [tuple(int(x) for x in part.split(":")) for part in a.schedule.split(",")] if a.schedule else PILOT_SCHEDULE
    S = dict(run_setting(ds, nh, a.arm)); S["chi_schedule"] = [(min(u, steps), e) for u, e in sched]; S["chi_every"] = 10
    r = Run(ds, a.arm, nh, a.seed, "cpu", S, get_rates(), steps=steps, tag="pilot" + a.tag, every=10)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()
    rec = dict(shape=a.shape, dataset=ds, arm=a.arm, nh=nh, n_v=r.n_v, N=r.N, seed=a.seed, steps=steps, rate=r.rate, chi_schedule=S["chi_schedule"], sigma_q=r.sigma_q, freeze_bias=r.freeze_bias,
               **O.pilot_record(r, steps))
    if rec["peak_first"]:
        rec["implied_ft"] = O.ft_schedule_from_pilot(rec["peak_first"], rec["departures"], steps)
    else:
        rec["implied_ft"] = dict(chi_schedule=[(steps, 10)], budget=steps, no_peak=True, note="no first-transition peak in the pilot: the ft rows run as pilot-length rows at the dense cadence")
    if not r.is_rbm:
        rec["absorption"] = r.absorption()
    p = ROOT / "pilots" / f"{ds}_{a.arm}_nh{nh}_s{a.seed}{('_' + a.tag) if a.tag else ''}.json"; jdump(rec, p); print(json.dumps(rec, default=str))


def cmd_schedule(a):
    out = jload(schedule_path()) if schedule_path().exists() else {}
    for p in sorted((ROOT / "pilots").glob("*_nh*_s0.json")):
        r = jload(p)
        key = f"{r['dataset']}_{r['arm']}_nh{r['nh']}_ft"
        if r.get("peak_first"):
            sch = O.ft_schedule_from_pilot(r["peak_first"], r["departures"], r["steps"]); sch["note"] = "first-transition row: the pilot's window with the dense cadence through the rise"
        else:
            sch = dict(r["implied_ft"])
        sch["pilot"] = p.name
        out[key] = sch; print(key, json.dumps(sch))
    jdump(out, schedule_path())


def cmd_run(a):
    ds, nh = shape_of(a.shape)
    key = f"{ds}_{a.arm}_nh{nh}_{a.tag}"
    if a.tag == "ft" and not (schedule_path().exists() and key in jload(schedule_path())):
        print("no schedule for", key); sys.exit(3)
    r = make_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag, every=a.every)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def queue_rows():
    """The rows in the declared order (plan.json order), as lane lines `pilot SHAPE ARM SEED` / `run SHAPE ARM SEED TAG`."""
    A, Bc, B3, Bm, Bl = [], [], [], [], []
    for sh in ("a", "b", "d500", "d1000", "d2000"):
        A.append(f"pilot {sh} rbm_t 0")
    for s in (1, 2, 3):
        for sh in ("a", "b"):
            A.append(f"run {sh} rbm_t {s} ft")
    for s in (1, 2):
        for sh in ("d500", "d1000", "d2000"):
            A.append(f"run {sh} rbm_t {s} ft")
    for sh in ("a", "b", "d500", "d1000", "d2000"):
        A.append(f"run {sh} rbm_t 0 full")
    for sh in ("a", "b"):
        A.append(f"run {sh} paper 0 full"); A.append(f"run {sh} rbm_pcd 0 full")
    core_arms = [f"{arm}_{qtag(q)}" for q in PART_B_CORE_Q for arm in ("paper", "frozen")] + ["frozen_q0"]
    for sh in ("d2000", "d500", "d1000"):
        for arm in core_arms:
            Bc.append(f"pilot {sh} {arm} 0")
    for arm in core_arms:
        Bc.append(f"run d500 {arm} 0 full")
    for sh in ("d500", "d1000", "d2000"):
        for arm in core_arms:
            Bc.append(f"run {sh} {arm} 1 ft")
    for sh in ("d500", "d1000", "d2000"):
        for arm in core_arms:
            B3.append(f"run {sh} {arm} 2 ft")
    m_arms = [f"{arm}_{qtag(q)}" for q in (0.0, 1.0, 4.0) for arm in ("paper", "frozen")]
    for arm in m_arms:
        Bm.append(f"pilot m28 {arm} 0")
    for s in (1, 2):
        for arm in m_arms:
            Bm.append(f"run m28 {arm} {s} ft")
    late_arms = [f"{arm}_{qtag(q)}" for q in PART_B_LATE_Q for arm in ("paper", "frozen")]
    for sh in ("d500", "d1000", "d2000"):
        for arm in late_arms:
            Bl.append(f"pilot {sh} {arm} 0")
    for s in (1, 2):
        for sh in ("d500", "d1000", "d2000"):
            for arm in late_arms:
                Bl.append(f"run {sh} {arm} {s} ft")
    return dict(part_a=A, part_b_core=Bc, part_b_third=B3, part_b_mnist=Bm, part_b_late=Bl)


def cmd_queue(a):
    rows = queue_rows()
    for name, lines in rows.items():
        (ROOT / f"rows_{name}.txt").write_text("\n".join(lines) + "\n")
        print(name, len(lines))
    (ROOT / "rows_all.txt").write_text("\n".join(sum(rows.values(), [])) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def finished_runs():
    out = {}
    for p in sorted((ROOT / "runs").glob("*/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out[d.name] = d
    return out


_COV_EIG = {}


def _data_cov_eig(dataset):
    """The data's covariance spectrum, once per dataset (the per-run reload with its eigendecomposition cost 10 s per row at N 2000)."""
    if dataset not in _COV_EIG:
        _COV_EIG[dataset] = C.get_data(dataset)["cov_eig"]
    return _COV_EIG[dataset]


def realization_of(d):
    M, cfg = C.load_run(d); dep = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    y = cur["u1"].get("chi_first"); fin = np.where(np.isfinite(y))[0] if y is not None else np.array([])
    src = "pilot" if "_pilot" in d.name else ("full" if d.name.endswith("_full") else "ft")
    present_ratio = bool(pf) and pf["ratio_peak_over_base"] >= 3.0 and pf["first_mode"] == 0
    align_at_peak = None
    if pf:
        ip = int(np.where(cur["u1"]["step"] == pf["step_at_peak"])[0][0]); align_at_peak = float(cur["u1"]["align"][ip]); pf["align_at_peak"] = align_at_peak
    # amendment 3: present also needs u1 on the data's mean mode at the peak (alignment at least 0.8, the departure criterion's align_min)
    present = present_ratio and align_at_peak is not None and align_at_peak >= 0.8
    under = bool(pf) and pf["w_half"] is not None and pf["w_half"] >= pf["w_at_peak"]
    # the ordered level: chi along covariance mode 1 at the end over the data's chi along that mode, |m| along u1 and the alignment at the end
    ce = _data_cov_eig(cfg["dataset"])
    end = {}
    for key, step in (("end", int(M["step"][-1])), ("s5000", 5000), ("s2000", 2000)):
        i = np.where(M["step"] == step)[0]
        if i.size and np.isfinite(M["chi_u1"][i[0]]):
            i = i[0]; c1 = base.mode_series(M, 1, "chi")[i] * cfg["n_v"]
            end[key] = dict(step=step, chi_mode1=float(c1), chi_mode1_over_data=float(c1 / ce[0]), mabs_u1=float(M["mabs_u1"][i]), align_u1=float(M["align_u1"][i]), best_mode_u1=int(M["best_mode_u1"][i]),
                            weff_u1=float(M["weff_u1"][i]), chi_u1=float(M["chi_u1"][i] * cfg["n_v"]), recon=float(M["recon_loglik_per_spin"][i]) if "recon_loglik_per_spin" in M else None,
                            sv1_over_edge=float(M["sv1"][i] / M["live_edge"][i]))
    absorb = jload(d / "absorption.json") if (d / "absorption.json").exists() else None
    ab_series = None
    if "absorb_h_total" in M:
        fin2 = np.isfinite(M["absorb_h_total"])
        ab_series = dict(step=M["step"][fin2].tolist(), h_total=M["absorb_h_total"][fin2].tolist(), h_bias=M["absorb_h_bias"][fin2].tolist(), v_total=M["absorb_v_total"][fin2].tolist(), v_bias=M["absorb_v_bias"][fin2].tolist())
    return dict(id=d.name, dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], source=src, steps=int(M["step"][-1]),
                sigma_q=cfg.get("sigma_q", 0.0), freeze_bias=cfg.get("freeze_bias", False), model=cfg["spec"]["model"],
                departures={b: v["step"] for b, v in dep.items()}, order=[b for _, b in sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])],
                peak_first=pf, present=present, present_ratio_only=present_ratio, align_at_peak=align_at_peak, under_resolved=under, window=[int(cur["u1"]["step"][fin[0]]), int(cur["u1"]["step"][fin[-1]])] if fin.size else None,
                n_chi_points=int(np.isfinite(M["chi_u1"]).sum()), seconds=float(M["t"][-1]), levels=end, absorption=absorb, absorption_series=ab_series, _curve=cur["u1"])


def row_stats(rs):
    """Per-configuration statistics over the resolved, present realizations."""
    ok = [r for r in rs if r["present"] and not r["under_resolved"] and r["source"] != "full"]
    e = dict(n=len(rs), n_present=sum(1 for r in rs if r["present"]), n_present_ratio_only=sum(1 for r in rs if r.get("present_ratio_only")), n_under_resolved=sum(1 for r in rs if r["under_resolved"]), n_full=sum(1 for r in rs if r["source"] == "full"),
             chi_peak=O.gstats([r["peak_first"]["chi_peak"] for r in ok]), chiabs_peak=O.gstats([r["peak_first"]["chiabs_peak"] for r in ok]),
             chi_peak_any=O.gstats([r["peak_first"]["chi_peak"] for r in rs if r["peak_first"] and r["source"] != "full"]), align_at_peak_mean=float(np.mean([r["align_at_peak"] for r in rs if r.get("align_at_peak") is not None])) if any(r.get("align_at_peak") is not None for r in rs) else None)
    for q in ("w_at_peak", "w_half", "step_at_peak", "chih_peak", "tau_peak", "tauh_peak", "chiabs_peak", "n_points_in_rise", "ratio_peak_over_base"):
        vals = [r["peak_first"].get(q) for r in ok if r["peak_first"].get(q) is not None]
        e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
    vals = [r["peak_first"]["w_at_peak"] - r["peak_first"]["w_half"] for r in ok if r["peak_first"].get("w_half") is not None]
    e["w_width_mean"] = float(np.mean(vals)) if vals else None
    e["chih_over_chi"] = float(np.mean([r["peak_first"]["chih_peak"] / r["peak_first"]["chi_peak"] for r in ok if r["peak_first"].get("chih_peak")])) if ok and any(r["peak_first"].get("chih_peak") for r in ok) else None
    for b in range(K_MODES + 1):
        vals = [r["departures"].get(str(b)) for r in rs if r["source"] != "ft" and r["departures"].get(str(b)) is not None]
        e[f"dep{b}_mean"] = float(np.mean(vals)) if vals else None
        e[f"dep{b}_n_absent"] = sum(1 for r in rs if r["source"] != "ft" and r["departures"].get(str(b)) is None)
    for key in ("s2000", "s5000", "end"):
        lv = [r["levels"][key] for r in rs if key in r["levels"] and (r["source"] != "ft")]
        if lv:
            e[f"level_{key}"] = {q: float(np.mean([v[q] for v in lv if v.get(q) is not None])) for q in ("chi_mode1_over_data", "mabs_u1", "align_u1", "weff_u1", "recon", "chi_u1", "sv1_over_edge") if any(v.get(q) is not None for v in lv)}
            e[f"level_{key}"]["n"] = len(lv); e[f"level_{key}"]["steps"] = sorted({v["step"] for v in lv})
    ab = [r["absorption"] for r in rs if r.get("absorption") and r["source"] != "ft" and "absorb_h_total" in r["absorption"]]
    if ab:
        e["absorption"] = {q: float(np.mean([x[q] for x in ab])) for q in ("absorb_h_total", "absorb_h_bias", "absorb_v_total", "absorb_v_bias", "pinned_h_frac", "absorb_h_corr") if all(q in x for x in ab)}
    return e


def cmd_analyze(a):
    runs = finished_runs(); mine = [realization_of(d) for d in runs.values()]
    od = jload(OFFDIAG_ROOT / "first_transition.json"); bach = jload(BACHTIS_ROOT / "first_transition.json")
    # ----- Part A: the matched RBM beside the circuit and the plain RBM, per shape
    partA = dict(table={}, ratio={}, fits={}, ordered={})
    ref = {}
    for arm in ("paper", "rbm_pcd"):
        ref[arm] = {}
        for k, e in od["table"].items():
            if e["arm"] == arm and e["chi_peak"]:
                ref[arm][(e["n_v"], e["nh"])] = dict(chi_peak=e["chi_peak"], w_at_peak=e["w_at_peak_mean"], w_width=e["w_width_mean"], chih_peak=e["chih_peak_mean"], tau_peak=e["tau_peak_mean"], chiabs_peak=e["chiabs_peak_mean"], step=e["step_at_peak_mean"],
                                                     values=[r["chi_peak"] for r in e["realizations"] if not r["under_resolved"]], chih_values=[r["chih_peak"] for r in e["realizations"] if not r["under_resolved"] and r.get("chih_peak")], source="offdiag")
        for k, e in bach["table"].items():
            if e["arm"] == arm and e["gmean_resolved"] and e["dataset"] in ("planted500", "planted1000", "planted2000", "mnist28") and e["nh"] == e["n_v"]:
                vals = [r["chi_peak"] for r in e["ft"] + e["pilots"]]; lg = np.log(vals)
                ref[arm][(e["n_v"], e["nh"])] = dict(chi_peak=dict(n=len(vals), gmean=float(np.exp(lg.mean())), log_sd=float(lg.std(ddof=1)), log_se=float(lg.std(ddof=1) / math.sqrt(len(vals))), values=vals, min=float(min(vals)), max=float(max(vals))),
                                                     w_at_peak=e.get("w_at_peak_resolved_mean"), w_width=e.get("w_width_resolved_mean"), chih_peak=e.get("chih_peak_resolved_mean"), tau_peak=e.get("tau_peak_resolved_mean"), chiabs_peak=None, step=None,
                                                     values=vals, chih_values=[r.get("chih_peak") for r in e["ft"] + e["pilots"] if r.get("chih_peak")], source="bachtis")
    tA = {}
    for r in mine:
        if r["arm"] != "rbm_t":
            continue
        tA.setdefault((r["n_v"], r["nh"]), []).append(r)
    for shp, rs in tA.items():
        partA["table"][f"{shp[0]}_{shp[1]}"] = dict(n_v=shp[0], nh=shp[1], rbm_t=row_stats(rs), paper=ref["paper"].get(shp), rbm_pcd=ref["rbm_pcd"].get(shp),
                                                     realizations=[{k: v for k, v in r.items() if k not in ("_curve", "absorption_series")} for r in rs])
    # the off-diagonal ratio per machine
    for arm in ("rbm_t", "paper", "rbm_pcd"):
        if arm == "rbm_t":
            ea = partA["table"].get("500_2000", {}).get("rbm_t", {}).get("chi_peak"); eb = partA["table"].get("2000_500", {}).get("rbm_t", {}).get("chi_peak")
        else:
            ea = (ref[arm].get((500, 2000)) or {}).get("chi_peak"); eb = (ref[arm].get((2000, 500)) or {}).get("chi_peak")
        if ea and eb:
            la, lb = math.log(ea["gmean"]), math.log(eb["gmean"]); se = math.sqrt((ea.get("log_se") or 0) ** 2 + (eb.get("log_se") or 0) ** 2)
            ratio = math.exp(lb - la)
            partA["ratio"][arm] = dict(peak_a_500_2000=ea["gmean"], peak_b_2000_500=eb["gmean"], ratio_b_over_a=ratio, log_se=se, ratio_16_84=[math.exp(lb - la - se), math.exp(lb - la + se)], n_a=ea["n"], n_b=eb["n"],
                                       verdict_for_rbm_t=("temperature_rule_whole" if 1.5 <= ratio <= 1.8 else ("beyond_temperature_rule" if 1.25 <= ratio <= 1.45 else "partial")) if arm == "rbm_t" else None)
    # the two-parameter law of chi_peak and chi^h_peak over the matched RBM's realizations, and the ladder's slope
    pts = [dict(n_v=r["n_v"], nh=r["nh"], chi_peak=r["peak_first"]["chi_peak"]) for r in mine if r["arm"] == "rbm_t" and r["present"] and not r["under_resolved"] and r["source"] != "full"]
    hpts = [dict(n_v=r["n_v"], nh=r["nh"], chi_peak=r["peak_first"]["chih_peak"]) for r in mine if r["arm"] == "rbm_t" and r["present"] and not r["under_resolved"] and r["source"] != "full" and r["peak_first"].get("chih_peak")]
    partA["fits"]["rbm_t"] = dict(visible=O.fit_two_parameter(pts), hidden=O.fit_two_parameter(hpts), n=len(pts))
    for arm in ("paper", "rbm_pcd"):
        vp = [dict(n_v=k[0], nh=k[1], chi_peak=v) for k, e in ref[arm].items() if k[0] in (500, 1000, 2000) for v in e["values"]]
        hp = [dict(n_v=k[0], nh=k[1], chi_peak=v) for k, e in ref[arm].items() if k[0] in (500, 1000, 2000) for v in e.get("chih_values", []) if v]
        partA["fits"][arm] = dict(visible=O.fit_two_parameter(vp), hidden=O.fit_two_parameter(hp), n=len(vp), note="over the same five shapes' realizations (the scouts' records), for a like-for-like fit beside the global fits of results/e4_rkm_offdiag/first_transition.json")
    lad = [(float(k[0]), partA["table"][f"{k[0]}_{k[1]}"]["rbm_t"]["chi_peak"]["gmean"]) for k in ((500, 500), (1000, 1000), (2000, 2000)) if f"{k[0]}_{k[1]}" in partA["table"] and partA["table"][f"{k[0]}_{k[1]}"]["rbm_t"]["chi_peak"]]
    partA["ladder_slope_rbm_t"] = O.slope_fit(lad); partA["ladder_rbm_t"] = lad
    # the ordered level: the full rows of this task (rbm_t everywhere, paper and rbm_pcd on a and b) and the Bachtis full rows on the ladder
    for r in mine:
        if r["source"] == "full":
            partA["ordered"][r["id"]] = dict(arm=r["arm"], n_v=r["n_v"], nh=r["nh"], steps=r["steps"], levels=r["levels"], departures=r["departures"])
    for name, d in B.runs_in(BACHTIS_ROOT).items():
        cfgp = d / "config.json"
        if not cfgp.exists():
            continue
        cfg = jload(cfgp)
        if cfg["dataset"] in ("planted500", "planted1000", "planted2000") and cfg["nh"] == cfg["n_v"] and cfg.get("tag", "") == "" and cfg["seed"] == 0:
            r = realization_of(d); partA["ordered"][f"bachtis:{name}"] = dict(arm=r["arm"], n_v=r["n_v"], nh=r["nh"], steps=r["steps"], levels=r["levels"], departures=r["departures"])
    # ----- Part B: per size, sigma_q and arm
    partB = dict(table={}, lost={}, growth={}, controls={})
    tB = {}
    for r in mine:
        if r["model"] == "rkm" and r["arm"] != "paper":
            tB.setdefault((r["dataset"], r["nh"], r["sigma_q"], r["freeze_bias"]), []).append(r)
    for key, rs in sorted(tB.items()):
        ds, nh, q, fz = key
        name = f"{ds}_nh{nh}_{'frozen' if fz else 'paper'}_{qtag(q)}"
        partB["table"][name] = dict(dataset=ds, nh=nh, n_v=rs[0]["n_v"], sigma_q=q, arm="frozen" if fz else "paper", sigma_q_mV=1000 * q * 0.5 / math.sqrt(0.1 * rs[0]["n_v"]), **row_stats(rs),
                                    realizations=[{k: v for k, v in r.items() if k not in ("_curve", "absorption_series")} for r in rs])
    # the controls (sigma_q 0, biases trainable): the Bachtis ladder rows and its mnist28 rows
    for k, e in bach["table"].items():
        if e["arm"] == "paper" and e["nh"] == e["n_v"] and e["dataset"] in ("planted500", "planted1000", "planted2000", "mnist28"):
            vals = [r["chi_peak"] for r in e["ft"] + e["pilots"]]
            partB["controls"][f"{e['dataset']}_nh{e['nh']}_paper_q0"] = dict(dataset=e["dataset"], nh=e["nh"], n_v=e["n_v"], sigma_q=0.0, arm="paper", chi_peak=O.gstats(vals), w_at_peak_mean=e.get("w_at_peak_resolved_mean"),
                                                                             w_width_mean=e.get("w_width_resolved_mean"), chih_peak_mean=e.get("chih_peak_resolved_mean"), tau_peak_mean=e.get("tau_peak_resolved_mean"),
                                                                             step_at_peak_mean=float(np.mean([r["step_at_peak"] for r in e["ft"] + e["pilots"] if r.get("step_at_peak")])) if any(r.get("step_at_peak") for r in e["ft"] + e["pilots"]) else None, source="bachtis")
    # lost / growth readings per arm
    for arm in ("paper", "frozen"):
        lost_q = None
        for q in SIGMA_Q:
            rows = [e for e in partB["table"].values() if e["arm"] == arm and e["sigma_q"] == q and e["dataset"].startswith("planted")]
            if rows and all(e["n_present"] == 0 for e in rows) and sum(e["n"] for e in rows) >= 1:
                lost_q = q; break
        partB["lost"][arm] = dict(sigma_q_lost=lost_q, per_sigma={qtag(q): {e["dataset"]: dict(n=e["n"], n_present=e["n_present"]) for e in partB["table"].values() if e["arm"] == arm and e["sigma_q"] == q} for q in SIGMA_Q})
        g = {}
        for q in SIGMA_Q:
            pk = {}
            for n in (500, 1000, 2000):
                e = partB["table"].get(f"planted{n}_nh{n}_{arm}_{qtag(q)}") if q > 0 or arm == "frozen" else partB["controls"].get(f"planted{n}_nh{n}_paper_q0")
                if e and e.get("chi_peak"):
                    pk[n] = dict(gmean=e["chi_peak"]["gmean"], n=e["chi_peak"]["n"], log_sd=e["chi_peak"].get("log_sd"), width=e.get("w_width_mean"), w_at_peak=e.get("w_at_peak_mean"), step=e.get("step_at_peak_mean"))
            if len(pk) >= 2:
                sf = O.slope_fit([(float(n), v["gmean"]) for n, v in pk.items()])
                g[qtag(q)] = dict(peaks=pk, slope=sf["slope"] if sf else None,
                                  growth_2000_over_1000=(pk[2000]["gmean"] / pk[1000]["gmean"]) if 2000 in pk and 1000 in pk else None,
                                  width_2000_over_1000=(pk[2000]["width"] / pk[1000]["width"]) if 2000 in pk and 1000 in pk and pk[2000].get("width") and pk[1000].get("width") else None)
        partB["growth"][arm] = g
    res = dict(part_a=partA, part_b=partB, realizations=[{k: v for k, v in r.items() if k not in ("_curve", "absorption_series")} for r in mine],
               note="first-transition chi peak along u1 (N_v normalization, paramagnet 1); the Bachtis estimator; the circuit's and the plain RBM's rows from results/e4_rkm_offdiag/first_transition.json and results/e4_rkm_bachtis/first_transition.json on the branch")
    jdump(res, ROOT / "analysis.json")
    write_tables(res)


def f3(x, fmt="{:.3g}"):
    return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"


def write_tables(res):
    A, Bp = res["part_a"], res["part_b"]
    L = ["# Part A: the matched RBM (rbm_t) beside the circuit (paper) and the plain RBM (rbm_pcd), per shape (analysis.json part_a)", "",
         "| N_v | N_h | machine | realizations (chi peak along u1) | gmean | log sd | w_eff at peak | width (w_eff) | hidden chi^h | chi^h / chi | tau | chiabs | step at peak |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(A["table"].items(), key=lambda kv: (kv[1]["n_v"] * kv[1]["nh"], kv[1]["n_v"])):
        for arm in ("paper", "rbm_pcd", "rbm_t"):
            x = e.get(arm)
            if not x:
                continue
            if arm == "rbm_t":
                c = x["chi_peak"]
                L.append(f"| {e['n_v']} | {e['nh']} | rbm_t | {', '.join(f'{v:.1f}' for v in c['values']) if c else '-'} | {f3(c['gmean'], '{:.1f}') if c else '-'} | {f3(c.get('log_sd'), '{:.3f}') if c else '-'} | {f3(x['w_at_peak_mean'], '{:.3f}')} | {f3(x['w_width_mean'], '{:.3f}')} | {f3(x['chih_peak_mean'])} | {f3(x['chih_over_chi'], '{:.2f}')} | {f3(x['tau_peak_mean'])} | {f3(x['chiabs_peak_mean'])} | {f3(x['step_at_peak_mean'], '{:.0f}')} |")
            else:
                c = x["chi_peak"]
                L.append(f"| {e['n_v']} | {e['nh']} | {arm} | {', '.join(f'{v:.1f}' for v in x['values'])} | {c['gmean']:.1f} | {f3(c.get('log_sd'), '{:.3f}')} | {f3(x['w_at_peak'], '{:.3f}')} | {f3(x['w_width'], '{:.3f}')} | {f3(x['chih_peak'])} | {f3(x['chih_peak'] / c['gmean'] if x.get('chih_peak') else None, '{:.2f}')} | {f3(x['tau_peak'])} | {f3(x['chiabs_peak'])} | {f3(x['step'], '{:.0f}')} |")
    L += ["", "# Part A: the off-diagonal ratio chi_peak(2000, 500) / chi_peak(500, 2000) per machine (analysis.json part_a ratio)", "", "| machine | peak (500, 2000) | peak (2000, 500) | ratio | 16 to 84 | verdict for rbm_t |", "|---|---|---|---|---|---|"]
    for arm, r in A["ratio"].items():
        L.append(f"| {arm} | {r['peak_a_500_2000']:.1f} (n {r['n_a']}) | {r['peak_b_2000_500']:.1f} (n {r['n_b']}) | {r['ratio_b_over_a']:.2f} | {r['ratio_16_84'][0]:.2f} to {r['ratio_16_84'][1]:.2f} | {r.get('verdict_for_rbm_t') or '-'} |")
    L += ["", "# Part A: the two-parameter law chi_peak = C N_v^alpha N_h^beta over the five shapes (analysis.json part_a fits)", "", "| machine | layer | n | alpha (N_v) | beta (N_h) | alpha - beta | rms log resid |", "|---|---|---|---|---|---|---|"]
    for arm, fs in A["fits"].items():
        for layer in ("visible", "hidden"):
            ft = fs.get(layer)
            if ft and not ft.get("degenerate"):
                L.append(f"| {arm} | {layer} | {ft['n']} | {ft['alpha_nv']:.3f} +- {ft['se_alpha']:.3f} | {ft['beta_nh']:.3f} +- {ft['se_beta']:.3f} | {ft['alpha_minus_beta']:.3f} +- {ft['se_alpha_minus_beta']:.3f} | {ft['rms_log_resid']:.3f} |")
    if A.get("ladder_slope_rbm_t"):
        L.append(f"\nrbm_t ladder (N_h = N_v): {A['ladder_rbm_t']} slope {A['ladder_slope_rbm_t']['slope']:.3f} (circuit 0.65, plain RBM 0.56 over the Bachtis ladder)")
    L += ["", "# Part A: the ordered level at the end of the full rows (analysis.json part_a ordered): chi along covariance mode 1 over the data's, |m| along u1, w_eff of u1", "",
          "| row | machine | N_v | N_h | steps | at step 5000: chi1 / data | |m| u1 | w_eff u1 | at the end: chi1 / data | |m| u1 | w_eff u1 | recon | departures (mean, 1, 2, 3, 4) |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(A["ordered"].items(), key=lambda kv: (kv[1]["n_v"], kv[1]["nh"], kv[1]["arm"])):
        l5 = e["levels"].get("s5000", {}); le = e["levels"].get("end", {})
        L.append(f"| {key} | {e['arm']} | {e['n_v']} | {e['nh']} | {e['steps']} | {f3(l5.get('chi_mode1_over_data'), '{:.3f}')} | {f3(l5.get('mabs_u1'), '{:.3f}')} | {f3(l5.get('weff_u1'), '{:.3f}')} | {f3(le.get('chi_mode1_over_data'), '{:.3f}')} | {f3(le.get('mabs_u1'), '{:.3f}')} | {f3(le.get('weff_u1'), '{:.3f}')} | {f3(le.get('recon'), '{:.4f}')} | {', '.join(str(e['departures'].get(str(b))) for b in range(5))} |")
    L += ["", "# Part B: quenched comparator offsets on the circuit (analysis.json part_b table); sigma_q in units of that layer's sigma_t; the sigma_q 0 trainable control is the Bachtis ladder", "",
          "| dataset | N | arm | sigma_q | mV (hidden) | n | present (ratio only) | peaks (chi along u1; any) | gmean (present) | connected chiabs | align u1 at peak | w_eff at peak | width | step at peak | peak / base | departures mean / 1 / 2 (seed-0 rows) | chi1 / data at 2000 | recon at 2000 | absorb h total / bias | absorb v total / bias | pinned h |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    rows = list(Bp["controls"].values()) + list(Bp["table"].values())
    for e in sorted(rows, key=lambda e: (e["dataset"] != "mnist28", e["n_v"], e["arm"] != "paper", e["sigma_q"])):
        c = e.get("chi_peak"); ab = e.get("absorption") or {}; lv = e.get("level_s2000") or {}
        deps = " / ".join(f3(e.get(f"dep{b}_mean"), "{:.0f}") + (f"(-{e[f'dep{b}_n_absent']})" if e.get(f"dep{b}_n_absent") else "") for b in range(3)) if "dep0_mean" in e else "-"
        ca = e.get("chi_peak_any") or c; cc = e.get("chiabs_peak")
        L.append(f"| {e['dataset']} | {e['n_v']} | {e['arm']} | {e['sigma_q']:g} | {f3(e.get('sigma_q_mV'), '{:.1f}')} | {e.get('n', c['n'] if c else 0)} | {e.get('n_present', '-')} ({e.get('n_present_ratio_only', '-')}) | {', '.join(f'{v:.1f}' for v in ca['values']) if ca else '-'} | {f3(c['gmean'], '{:.1f}') if c else 'lost'} | {f3(cc['gmean'], '{:.1f}') if cc else '-'} | {f3(e.get('align_at_peak_mean'), '{:.2f}')} | {f3(e.get('w_at_peak_mean'), '{:.3f}')} | {f3(e.get('w_width_mean'), '{:.3f}')} | {f3(e.get('step_at_peak_mean'), '{:.0f}')} | {f3(e.get('ratio_peak_over_base_mean'), '{:.1f}')} | {deps} | {f3(lv.get('chi_mode1_over_data'), '{:.3f}')} | {f3(lv.get('recon'), '{:.4f}')} | {f3(ab.get('absorb_h_total'), '{:.3f}')} / {f3(ab.get('absorb_h_bias'), '{:.3f}')} | {f3(ab.get('absorb_v_total'), '{:.3f}')} / {f3(ab.get('absorb_v_bias'), '{:.3f}')} | {f3(ab.get('pinned_h_frac'), '{:.3f}')} |")
    L += ["", "# Part B: the peak's growth with N at each sigma_q (analysis.json part_b growth) and the sigma_q at which the first transition is lost (part_b lost)", "",
          "| arm | sigma_q | peaks N 500 / 1000 / 2000 | slope | peak 2000 / 1000 | width 2000 / 1000 |", "|---|---|---|---|---|---|"]
    for arm, g in Bp["growth"].items():
        for q, v in g.items():
            pk = v["peaks"]
            L.append(f"| {arm} | {q} | {' / '.join(f3(pk.get(n, {}).get('gmean'), '{:.1f}') for n in (500, 1000, 2000))} | {f3(v['slope'], '{:.2f}')} | {f3(v['growth_2000_over_1000'], '{:.2f}')} | {f3(v['width_2000_over_1000'], '{:.2f}')} |")
    for arm, l in Bp["lost"].items():
        L.append(f"\n{arm}: first transition lost at sigma_q {l['sigma_q_lost']} (per sigma_q: {json.dumps(l['per_sigma'])})")
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); A, Bp = res["part_a"], res["part_b"]
    runs = finished_runs(); mine = {d.name: realization_of(d) for d in runs.values()}
    cols = {"paper": "C0", "rbm_pcd": "C2", "rbm_t": "C3"}
    # 1. Part A: the first-transition peak against N_v and N_h per machine; the off-diagonal rises of the three machines
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for key, e in A["table"].items():
        for arm in ("paper", "rbm_pcd", "rbm_t"):
            x = e.get(arm)
            if not x:
                continue
            vals = x["chi_peak"]["values"] if arm == "rbm_t" and x["chi_peak"] else (x["values"] if arm != "rbm_t" else [])
            mk = "s" if e["n_v"] != e["nh"] else "o"
            for v in vals:
                ax[0].plot(e["n_v"], v, mk, color=cols[arm], ms=5, alpha=0.6); ax[1].plot(e["nh"], v, mk, color=cols[arm], ms=5, alpha=0.6)
    for arm, r in A["ratio"].items():
        ax[0].plot([], [], "o", color=cols[arm], label=f"{arm}: (500,2000) {r['peak_a_500_2000']:.1f}, (2000,500) {r['peak_b_2000_500']:.1f}, ratio {r['ratio_b_over_a']:.2f}")
    for x_, xl in zip(ax[:2], ("N_v", "N_h")):
        x_.set_xscale("log"); x_.set_yscale("log"); x_.set_xlabel(xl); x_.set_ylabel("first-transition peak, N_v chi along u1"); x_.legend(fontsize=7)
    ax[0].set_title("squares: off-diagonal shapes; circles: the ladder (paper blue, rbm_pcd green, rbm_t red)", fontsize=8)
    for r in mine.values():
        if r["arm"] == "rbm_t" and r["n_v"] != r["nh"] and r["source"] != "full":
            c = r["_curve"]; fin = np.isfinite(c["chi_first"])
            ax[2].plot(c["w"][fin], c["chi"][fin], "o-", ms=2.5, lw=0.9, color="C3" if r["n_v"] == 500 else "C1", alpha=0.7, label=f"rbm_t ({r['n_v']}, {r['nh']}) seed {r['seed']}: {r['peak_first']['chi_peak']:.1f}" if r["peak_first"] else None)
    ax[2].axvline(1.0, color="k", ls=":", lw=0.8); ax[2].set_yscale("log"); ax[2].set_xlabel("w_eff of u1"); ax[2].set_ylabel("N_v chi along u1 (first window)"); ax[2].legend(fontsize=6); ax[2].set_xlim(0.5, 1.6)
    ax[2].set_title("rbm_t off-diagonal rises (red (500, 2000), orange (2000, 500))", fontsize=8)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part_a_peaks.png", dpi=120); plt.close(fig)
    # 2. Part B: the peak against sigma_q per size and arm, and against N per sigma_q
    fig, ax = plt.subplots(1, 3, figsize=(17, 5))
    for i, arm in enumerate(("paper", "frozen")):
        for n, col in ((500, "C0"), (1000, "C1"), (2000, "C2"), (784, "C4")):
            qs, pk, lo, hi = [], [], [], []
            for e in list(Bp["controls"].values()) + list(Bp["table"].values()):
                if e["n_v"] == n and (e["arm"] == arm or (e["sigma_q"] == 0 and arm == "paper")) and e.get("chi_peak"):
                    qs.append(e["sigma_q"]); pk.append(e["chi_peak"]["gmean"]); lo.append(e["chi_peak"]["min"]); hi.append(e["chi_peak"]["max"])
                if e["n_v"] == n and e["arm"] == arm and not e.get("chi_peak") and e.get("n", 0) > 0 and e["sigma_q"] > 0:
                    ca = e.get("chi_peak_any")        # lost: the largest chi event inside the window, hollow (not the mean's ordering)
                    for v in (ca["values"] if ca else [1.0]):
                        ax[i].plot(e["sigma_q"], v, "x" if not ca else "o", color=col, ms=7, mfc="none")
            if qs:
                o = np.argsort(qs); qs, pk, lo, hi = np.array(qs)[o], np.array(pk)[o], np.array(lo)[o], np.array(hi)[o]
                ax[i].errorbar(np.maximum(qs, 0.03), pk, yerr=[pk - lo, hi - pk], fmt="o-", color=col, ms=5, capsize=3, label=f"N_v {n}")
        ax[i].axvspan(0.1, 0.25, color="gray", alpha=0.12)
        ax[i].set_xscale("log"); ax[i].set_yscale("log"); ax[i].set_xlabel("sigma_q / sigma_t (the control at 0.03)"); ax[i].set_ylabel("first-transition peak (hollow: lost rows, largest chi event)"); ax[i].set_title(f"{arm} biases; shaded: the loss bracket"); ax[i].legend(fontsize=7)
    for arm, ls in (("paper", "-"), ("frozen", "--")):
        for q, v in Bp["growth"].get(arm, {}).items():
            pk = v["peaks"]; ns = sorted(int(k) for k in pk)
            ax[2].plot(ns, [pk[str(n)]["gmean"] if str(n) in pk else pk[n]["gmean"] for n in ns], "o" + ls, label=f"{arm} {q}: slope {f3(v['slope'], '{:.2f}')}")
    ax[2].set_xscale("log"); ax[2].set_yscale("log"); ax[2].set_xlabel("N (N_h = N_v)"); ax[2].set_ylabel("first-transition peak"); ax[2].legend(fontsize=6); ax[2].set_title("the peak's growth with N at each sigma_q")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part_b_peaks.png", dpi=120); plt.close(fig)
    # 3. Part B: the chi rises against w_eff per size at every sigma_q (seed-0 rows), both arms; the absorption series
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    for j, n in enumerate((500, 1000, 2000)):
        for i, arm in enumerate(("paper", "frozen")):
            for r in mine.values():
                if r["model"] == "rkm" and r["n_v"] == n and r["nh"] == n and r["seed"] == 0 and r["source"] == "pilot" and (r["freeze_bias"] == (arm == "frozen")) and r["arm"] != "paper":
                    c = r["_curve"]
                    ax[i, j].plot(c["w"], c["chi"], "-", lw=0.9, alpha=0.8, label=f"sigma_q {r['sigma_q']:g}: peak {r['peak_first']['chi_peak']:.1f}{'' if r['present'] else ' (lost)'}" if r["peak_first"] else f"sigma_q {r['sigma_q']:g}: no peak")
            ax[i, j].axvline(1.0, color="k", ls=":", lw=0.8); ax[i, j].set_yscale("log"); ax[i, j].set_xlabel("w_eff of u1"); ax[i, j].set_ylabel("N_v chi along u1 (whole row)"); ax[i, j].set_title(f"{arm}, N {n}: seed-0 rows", fontsize=9); ax[i, j].legend(fontsize=6); ax[i, j].set_xlim(0.5, 1.8)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part_b_rises.png", dpi=120); plt.close(fig)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for r in mine.values():
        if r["model"] == "rkm" and r["sigma_q"] > 0 and r["absorption_series"] and r["seed"] == 0 and r["source"] == "pilot" and r["dataset"].startswith("planted"):
            s = r["absorption_series"]; i = 0 if not r["freeze_bias"] else 1
            ax[i].plot(s["step"], s["h_total"], "-", lw=0.9, label=f"N {r['n_v']} sigma_q {r['sigma_q']:g}: total (end {s['h_total'][-1]:.3f}), bias {s['h_bias'][-1]:.3f}")
            ax[i].plot(s["step"], s["h_bias"], ":", lw=0.9, color=ax[i].lines[-1].get_color())
    for i, arm in enumerate(("paper", "frozen")):
        ax[i].set_xlabel("update"); ax[i].set_ylabel("hidden offset absorbed (slope of the relaxed-voltage shift on t_q)"); ax[i].set_title(f"{arm} biases: solid total, dotted the bias's part", fontsize=9); ax[i].legend(fontsize=6); ax[i].axhline(0, color="k", lw=0.5)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part_b_absorption.png", dpi=120); plt.close(fig)
    print("figures written")


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_disorder_agent",
             task="clln-edges E4 (task clln-e4-rkm-disorder): the temperature-matched RBM and quenched comparator mismatch on the binarized Kirchhoff machine; CPU only, single-thread torch, lanes on logical cores 15, 4 and 6 at most, no GPU process",
             proc_pattern="e4_rkm_disorder.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - (0 if a.zero else int(a.cpu)), gpu_procs=8, note="amendment 1 (coordinator 001, 2026-10-26T23:21Z, the word): this task outranks every other job on the machine; single-thread lanes on logical cores 15, 4, 6, 7, 8, 16, 22, 23, 24, 12, 13, 14, 28, 29 (amendment 4, coordinator 002); the pace rule is suspended (the replica's pace is logged only)"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: effort 4's RKM question (the temperature rule and comparator mismatch); rows costed in results/e4_rkm_disorder/bench.json")
    jdump(d, COORD); print("wrote", COORD)


def cmd_status(a):
    runs = finished_runs(); n_live = len(list((ROOT / "runs").glob("*/log.txt"))) - len(runs)
    print(f"finished rows {len(runs)}, started-unfinished {n_live}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("derive", "data", "declare", "schedule", "figures", "queue", "analyze", "status"):
        sub.add_parser(name)
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+", default=list(SHAPES)); s.add_argument("--arms", nargs="+", default=["rbm_t", "paper_q1", "frozen_q1"]); s.add_argument("--n-upd", type=int, default=10)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default=""); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(SHAPES)); s.add_argument("--arm", required=True)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default="ft"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
