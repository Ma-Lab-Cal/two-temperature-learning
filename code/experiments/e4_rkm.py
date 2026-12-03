"""Task clln-e4-rkm: the Restricted Kirchhoff Machine on the lockstep cells and the Bachtis cascade (RESEARCH_PLAN.md effort 4 Q4).

Commands (results under results/e4_rkm/):
  tables     build and gate the device tables (nmos, schottky) and plot the pair laws
  data       generate the planted dataset and report its second-moment spectrum against the planted modes
  check      construction checks: grid conditionals against the Gaussian closed form, block Gibbs and Langevin against the exact
             Gaussian, Langevin against grid Gibbs on the nMOS law, the exact gradient against finite differences (Gaussian and RBM)
  size       the rate pilot (the first departure at a declared fraction of the budget on the exact linear arm) and the update-ratio
             sizing of the nonlinear local rules
  declare / amend
  run        one arm at one hidden size and seed: --arm {tlin_exact, tlin_local, paper, rbm_exact, rbm_pcd, tnmos_local, tnmos_exact,
             tsch_local, tsch_exact} --nh N --seed S
  queue      print the declared run list (for a shell queue)
  analyze    departures, order, widths, slowing, finite size: analysis.json and tables.md
  figures    the figures
  coord      the compute coordination file
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_rkm"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_agent.json")
K_MODES = 4                        # planted modes (the center of mass plus three)
N_TRACK = 8                        # singular values tracked in the metrics


def utcnow():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def jdump(obj, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, torch.Tensor):
        return o.detach().cpu().tolist()
    raise TypeError(str(type(o)))


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(run_dir, msg):
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    if run_dir is not None:
        with open(Path(run_dir) / "log.txt", "a") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# the declared setting (filled by `declare`; the defaults here are the values the pilot sizes and the declaration records)
# ---------------------------------------------------------------------------------------------------------------------
SETTING = dict(
    n_v=20, data=dict(c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
    v0=rkm.V0, sigma0=1e-3, g_leak=1e-4, noise_frac=0.5, beta_paper=0.1, grid=601, y_margin=1.0,
    sizes=dict(linear=[10, 20, 40, 80], paper=[10, 20, 40, 80], rbm=[10, 20, 40, 80], nmos=[20, 40], schottky=[20]),
    seeds=[0, 1, 2], batch=64, k_pcd=1, k_long=5, b_long=64, steps=20000, every=100, chi_every=1000, chi_sweeps=300, chi_chains=64, jac_every=2000,
    rbm_sigma0=0.01, rbm_batch=64, grid_table=301, chunk_rows=16,
)


def temperature_of(n_v, sigma0, g_leak, noise_frac, v0):
    """T such that the thermal std of a hidden node at the init is noise_frac times the spin amplitude v0/2 (linear law):
    var(y | x) = T / (2 M), M = N_v sigma0 sqrt(2/pi) + g_leak."""
    M = n_v * sigma0 * math.sqrt(2 / math.pi) + g_leak
    return 2 * M * (noise_frac * 0.5 * v0) ** 2


# ---------------------------------------------------------------------------------------------------------------------
# tables and data
# ---------------------------------------------------------------------------------------------------------------------
def table_path(kind):
    return ROOT / "tables" / f"{kind}.pt"


def get_law(kind, device="cpu", dtype=torch.float64):
    if kind == "linear":
        return rkm.LinearLaw()
    p = table_path(kind)
    if p.exists():
        law = torch.load(p, weights_only=False)
        law.I = law.I.to(device=device, dtype=dtype); law.calF = law.calF.to(device=device, dtype=dtype)
        law.dcalF_dtheta = law.dcalF_dtheta.to(device=device, dtype=dtype)
        return law
    law = rkm.TableLaw(kind, device="cpu")
    p.parent.mkdir(parents=True, exist_ok=True); torch.save(law, p)
    return get_law(kind, device, dtype)


def cmd_tables(a):
    out = {}
    for kind in ("nmos", "schottky"):
        t = time.time(); law = get_law(kind)
        d = torch.tensor([2.5e-3, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0], dtype=torch.float64)
        rows = []
        for ov in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0):
            th = torch.full_like(d, rkm.VTO + ov)
            I = law.current(d, th); Im = law.current(-d, th)
            rows.append(dict(overdrive=ov, d=d.tolist(), I=I.tolist(), I_neg=Im.tolist(), g_small=float(I[0] / d[0]),
                             g_lin=float(rkm.BETA_LIN * ov), g_lin_series=float(1 / (1 / max(rkm.BETA_LIN * ov, 1e-12) + law.rd + law.rs))))
        # knob-derivative check: the table's dcalF/dtheta against a finite difference of the co-content in w
        dd = torch.tensor([0.1, 0.3, 0.6, 1.0]); w = torch.tensor([5e-4, 1e-3, 2e-3, 4e-3])
        h = 1e-6
        fd = (law.pair_energy(dd, w + h) - law.pair_energy(dd, w - h)) / (2 * h)
        an = law.pair_dE_dw(dd, w)
        out[kind] = dict(n_d=law.n_d, n_t=law.n_t, d_step=law.h_d, theta_step=law.h_t, max_chain_residual_A=law.max_residual,
                         rd=law.rd, rs=law.rs, diode=law.diode, rows=rows, build_s=round(time.time() - t, 1),
                         dE_dw_fd_rel_err=float(((fd - an).abs() / an.abs()).max()), gate_ref="midpoint" if kind == "nmos" else "b")
        print(kind, "chain residual", law.max_residual, "dE/dw fd rel err", out[kind]["dE_dw_fd_rel_err"])
    jdump(out, ROOT / "tables" / "tables_check.json")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, kind in enumerate(("nmos", "schottky")):
            law = get_law(kind); d = torch.linspace(-2, 2, 801)
            for ov in (0.0, 0.5, 1.0, 2.0):
                th = torch.full_like(d, rkm.VTO + ov)
                ax[k].plot(d, law.current(d, th) * 1e3, label=f"theta - vto = {ov} V")
                ax[k].plot(d, (law.current(d, th) - law.current(-d, th)) * 1e3, ":", color=ax[k].lines[-1].get_color())
            ax[k].set_title(f"{kind}: I(d) (solid) and the twin pair's force I(d) - I(-d) (dotted)"); ax[k].set_xlabel("drop d (V)"); ax[k].set_ylabel("mA"); ax[k].legend(fontsize=7)
        fig.tight_layout(); (ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "laws.png", dpi=130)
    except Exception as e:  # pragma: no cover
        print("figure skipped:", e)


def data_path():
    return ROOT / "data" / "planted.npz"


def get_data(setting=None):
    setting = setting or SETTING
    p = data_path()
    if not p.exists():
        D = rkm.PlantedData(n_v=setting["n_v"], c=tuple(setting["data"]["c"]), noise=setting["data"]["noise"],
                            n_samples=setting["data"]["n_samples"], seed=setting["data"]["seed"]).generate()
        p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, **D)
    D = dict(np.load(p))
    D.update(rkm.data_modes(D["spins"]))
    return D


def cmd_data(a):
    D = get_data()
    S = D["spins"]; xi = D["xi"]
    al = np.abs(D["cov_modes"][:, :K_MODES + 2].T @ xi.T / math.sqrt(S.shape[1]))  # covariance modes x planted (xi rows have unit rms, norm sqrt(n_v))
    mean_dir = D["mean"] / np.linalg.norm(D["mean"]); mean_vs_xi = np.abs(mean_dir @ xi.T / math.sqrt(S.shape[1]))
    rep = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), c=D["c"].tolist(), mean_abs=float(np.abs(D["mean"]).mean()),
               second_moment_eig=D["eig"].tolist(), cov_eig=D["cov_eig"].tolist(), align_cov_modes_vs_planted=al.tolist(), mean_vs_planted=mean_vs_xi.tolist(),
               cov_gaps=[float(D["cov_eig"][i] - D["cov_eig"][i + 1]) for i in range(K_MODES + 1)], cov_bulk_mean=float(D["cov_eig"][K_MODES - 1:].mean()),
               note="the coupling matrix's cascade is over the centered covariance modes (cov_eig, cov_modes); the data mean is carried by the visible bias edges")
    jdump(rep, ROOT / "data" / "data_report.json")
    print(json.dumps(rep, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# construction checks
# ---------------------------------------------------------------------------------------------------------------------
def make_rkm(law_kind, n_v, n_h, form, seed, device, setting=None, sigma0=None):
    setting = setting or SETTING
    sigma0 = setting["sigma0"] if sigma0 is None else sigma0
    T = temperature_of(n_v, sigma0, setting["g_leak"], setting["noise_frac"], setting["v0"])
    grid = setting.get("grid_table", setting["grid"]) if law_kind != "linear" else setting["grid"]
    cfg = rkm.RKMConfig(n_v=n_v, n_h=n_h, law=law_kind, form=form, v0=setting["v0"], temperature=T, beta_paper=setting["beta_paper"],
                        g_leak=setting["g_leak"], sigma0=sigma0, grid=grid, y_margin=setting["y_margin"], seed=seed)
    m = rkm.TwinRKM(cfg, get_law(law_kind, device), device=device)
    m.chunk_rows = int(setting.get("chunk_rows", 8))
    return m


def cmd_check(a):
    device = a.device
    torch.manual_seed(0)
    out = {}
    D = get_data(); X = torch.tensor(D["spins"][:256] * 0.5 * SETTING["v0"], device=device, dtype=torch.float64)
    # (a) linear law: the grid conditional against the closed form
    m = make_rkm("linear", 20, 8, "thermal", 0, device)
    gen = torch.Generator(device=device).manual_seed(1)
    m.a = 2e-4 * torch.randn(20, generator=gen, device=device, dtype=torch.float64); m.b = 2e-4 * torch.randn(8, generator=gen, device=device, dtype=torch.float64)
    m1, m2 = m.cond_y(X, exact_linear=True); g1, g2 = m.cond_y(X, exact_linear=False)
    out["grid_vs_closed_form"] = dict(mean_abs_err_V=float((m1 - g1).abs().max()), second_moment_rel_err=float(((m2 - g2).abs() / m2).max()),
                                      cond_std_V=float((m2 - m1 * m1).sqrt().mean()), grid_step_V=m.h_grid, temperature_W=m.cfg.temperature)
    # (b) block Gibbs (closed form and grid) and Langevin against the exact Gaussian
    G = m.gaussian(); mu, Sig = G["mu"], G["Sigma"]
    B = 256; x = X[:B].clone()
    xs = []
    xg, yg = x.clone(), None
    for t in range(3000):
        xg, yg = m.gibbs(xg, 1, gen)
        if t >= 500 and t % 5 == 0:
            xs.append(torch.cat([xg, yg], 1))
    Z = torch.cat(xs, 0)
    def moment_err(Z):
        mz = Z.mean(0); Cz = torch.cov(Z.T)
        return dict(mean_abs_err_V=float((mz - mu).abs().max()), cov_rel_fro=float(torch.linalg.norm(Cz - Sig) / torch.linalg.norm(Sig)),
                    var_rel_err_max=float(((torch.diagonal(Cz) - torch.diagonal(Sig)).abs() / torch.diagonal(Sig)).max()), n_rows=int(Z.shape[0]))
    out["gibbs_closed_form_vs_gaussian"] = moment_err(Z)
    # grid Gibbs on the same linear network
    xs = []; xg = x.clone()
    for t in range(3000):
        yg = m.sample_y(xg, gen, exact_linear=False); xg = m.sample_x(yg, gen, exact_linear=False)
        if t >= 500 and t % 5 == 0:
            xs.append(torch.cat([xg, yg], 1))
    out["gibbs_grid_vs_gaussian"] = moment_err(torch.cat(xs, 0))
    # Langevin: dt from the stiffest node conductance (M_max): stable for dt < 1 / M_max roughly (unit capacitance)
    Mmax = float(max((m.W.abs().sum(1) + m.a.abs() + m.cfg.g_leak).max(), (m.W.abs().sum(0) + m.b.abs() + m.cfg.g_leak).max()))
    dt = 0.02 / Mmax
    traj, xl, yl = m.langevin(x.clone(), torch.zeros(B, 8, device=device, dtype=torch.float64), 100000, dt, gen, thin=25)
    Zl = traj[traj.shape[0] // 4:].reshape(-1, 28)
    out["langevin_vs_gaussian"] = dict(moment_err(Zl), dt_s_per_F=dt, n_steps=100000)
    # (c) nMOS law: Langevin against grid Gibbs on a small network
    mn = make_rkm("nmos", 6, 4, "thermal", 0, device)
    xs = []; xg = x[:, :6].clone()
    for t in range(4000):
        xg, yg = mn.gibbs(xg, 1, gen)
        if t >= 500 and t % 5 == 0:
            xs.append(torch.cat([xg, yg], 1))
    Zg = torch.cat(xs, 0)
    Mmax = float(max((mn.W.abs().sum(1) + mn.cfg.g_leak).max(), (mn.W.abs().sum(0) + mn.cfg.g_leak).max()))
    # the nonlinear law's force is up to a few times the linear conductance at a volt of drop: a smaller step
    dt = 0.005 / Mmax
    traj, _, _ = mn.langevin(x[:, :6].clone(), torch.zeros(B, 4, device=device, dtype=torch.float64), 150000, dt, gen, thin=25)
    Zl = traj[traj.shape[0] // 4:].reshape(-1, 10)
    mg, Cg = Zg.mean(0), torch.cov(Zg.T); ml, Cl = Zl.mean(0), torch.cov(Zl.T)
    out["nmos_langevin_vs_grid_gibbs"] = dict(mean_abs_diff_V=float((mg - ml).abs().max()), cov_rel_fro=float(torch.linalg.norm(Cg - Cl) / torch.linalg.norm(Cg)),
                                             var_rel_diff_max=float(((torch.diagonal(Cg) - torch.diagonal(Cl)).abs() / torch.diagonal(Cg)).max()),
                                             std_V=float(torch.diagonal(Cg).sqrt().mean()), dt=dt, gibbs_rows=int(Zg.shape[0]), langevin_rows=int(Zl.shape[0]))
    # (d) the exact gradient of the Gaussian log-likelihood against finite differences (full data moments)
    Xd = torch.tensor(D["spins"] * 0.5 * SETTING["v0"], device=device, dtype=torch.float64)
    gW, ga, gb = exact_gradient_linear(m, Xd)
    eps = 1e-7; errs = []
    rng = np.random.default_rng(0)
    for _ in range(12):
        i, j = rng.integers(20), rng.integers(8)
        W0 = m.W.clone(); m.W = W0.clone(); m.W[i, j] += eps; lp = m.gaussian_loglik(Xd); m.W = W0.clone(); m.W[i, j] -= eps; lm = m.gaussian_loglik(Xd); m.W = W0
        fd = float((lp - lm) / (2 * eps)); errs.append(dict(i=int(i), j=int(j), fd=fd, formula=float(gW[i, j]), rel=abs(fd - float(gW[i, j])) / max(abs(fd), 1e-30)))
    out["gaussian_gradient_fd"] = dict(max_rel=max(e["rel"] for e in errs), samples=errs)
    # (e) the RBM's exact gradient against finite differences
    rb = rkm.BinaryRBM(12, 6, 0.3, 0, device=device, dtype=torch.float64)
    Xr = torch.tensor(D["spins"][:2000, :12], device=device, dtype=torch.float64)
    ex = rb.exact(); dm = rb.data_moments(Xr); g = dm["xy"] - ex["xy"]
    errs = []
    for _ in range(8):
        i, j = rng.integers(12), rng.integers(6)
        W0 = rb.W.clone(); rb.W = W0.clone(); rb.W[i, j] += eps; lp = rb.loglik(Xr); rb.W = W0.clone(); rb.W[i, j] -= eps; lm = rb.loglik(Xr); rb.W = W0
        fd = float((lp - lm) / (2 * eps)); errs.append(dict(i=int(i), j=int(j), fd=fd, formula=float(g[i, j]), rel=abs(fd - float(g[i, j])) / max(abs(fd), 1e-30)))
    out["rbm_gradient_fd"] = dict(max_rel=max(e["rel"] for e in errs), samples=errs)
    # (f) the paper's rule on binarized states equals the product rule
    mp = make_rkm("linear", 20, 8, "binarized", 0, device)
    yb = mp.binarize(mp.relax_y(X), 20, gen)
    st = mp.pair_stats_from_samples(X, yb)["d2"]
    prod = -2 * mp.sgn(mp.W) * (X.T @ yb / X.shape[0]) + 0.5 * mp.cfg.v0 ** 2 / 2 * 2 * 0.5   # (x - s y)^2 = x^2 + y^2 - 2 s x y with x^2 = y^2 = v0^2/4
    prod = (0.25 + 0.25) * mp.cfg.v0 ** 2 - 2 * mp.sgn(mp.W) * (X.T @ yb / X.shape[0])
    out["paper_rule_is_product_rule"] = dict(max_abs_diff=float((st - prod).abs().max()))
    jdump(out, ROOT / "checks.json")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "samples"} for k, v in out.items()}, indent=1))


def exact_gradient_linear(m: rkm.TwinRKM, Xd: torch.Tensor):
    """(dL/dW, dL/da, dL/db) of the mean Gaussian log-likelihood of the rows Xd, by the contrast of the exact data-phase and
    model-phase expectations of dE/dw = s d^2 (linear law): dL/dw = -(1/T) [<s d^2>_data - <s d^2>_model]."""
    my, vy = m._linear_cond(Xd, m.W, m.b)
    xx = (Xd * Xd).mean(0); yy = (vy + my * my).mean(0); xy = Xd.T @ my / Xd.shape[0]
    sd = m.pair_stats_from_moments(xx, yy, xy, Xd.mean(0), my.mean(0))
    mm = m.exact_model_moments()
    sm = m.pair_stats_from_moments(mm["xx"], mm["yy"], mm["xy"], mm["x"], mm["y"])
    s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
    T = m.cfg.temperature
    return (-(s * (sd["d2"] - sm["d2"])) / T, -(sa * (sd["da2"] - sm["da2"])) / T, -(sb * (sd["db2"] - sm["db2"])) / T)


# ---------------------------------------------------------------------------------------------------------------------
# arms
# ---------------------------------------------------------------------------------------------------------------------
ARMS = {
    "tlin_exact": dict(model="rkm", law="linear", form="thermal", rule="exact"),
    "tlin_local": dict(model="rkm", law="linear", form="thermal", rule="local"),
    "paper": dict(model="rkm", law="linear", form="binarized", rule="local"),
    "rbm_exact": dict(model="rbm", rule="exact"),
    "rbm_pcd": dict(model="rbm", rule="local"),
    "tnmos_local": dict(model="rkm", law="nmos", form="thermal", rule="local"),
    "tnmos_exact": dict(model="rkm", law="nmos", form="thermal", rule="exact"),
    "tsch_local": dict(model="rkm", law="schottky", form="thermal", rule="local"),
    "tsch_exact": dict(model="rkm", law="schottky", form="thermal", rule="exact"),
    "pnmos": dict(model="rkm", law="nmos", form="binarized", rule="local"),
    "psch": dict(model="rkm", law="schottky", form="binarized", rule="local"),
}


def run_id(arm, nh, seed, tag=""):
    return f"{arm}_nh{nh}_s{seed}{('_' + tag) if tag else ''}"


class Run:
    """One training run of one arm with the declared observables."""

    def __init__(self, arm, nh, seed, device, setting, rates, steps=None, tag="", every=None, duty=1.0):
        self.arm, self.nh, self.seed, self.device = arm, nh, seed, device
        self.duty = float(duty)                   # fraction of wall time this process may keep the card busy (sleep the rest, task clln-e4-rkm's 1.5x rule)
        self.spec = ARMS[arm]; self.setting = setting; self.tag = tag
        self.steps = steps or setting["steps"]; self.every = every or setting["every"]
        self.id = run_id(arm, nh, seed, tag); self.dir = ROOT / "runs" / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        D = get_data(setting); self.D = D
        n_v = setting["n_v"]; self.n_v = n_v
        mean_dir = D["mean"] / np.linalg.norm(D["mean"])
        self.modes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :K_MODES]], 1)     # (n_v, 5): mode 0 the center of mass, 1..4 the covariance modes
        self.half = 1.0 if ARMS[arm]["model"] == "rbm" else 0.5 * setting["v0"]
        self.gen = torch.Generator(device=device).manual_seed(1000 + seed)
        self.rng = np.random.default_rng(seed)
        if self.spec["model"] == "rbm":
            self.X = torch.tensor(D["spins"], device=device, dtype=torch.float32)
            self.model = rkm.BinaryRBM(n_v, nh, setting["rbm_sigma0"], seed, device=device)
            self.rate = rates["rbm"]; self.batch = setting["rbm_batch"]
        else:
            self.X = torch.tensor(D["spins"] * self.half, device=device, dtype=torch.float64)
            self.model = make_rkm(self.spec["law"], n_v, nh, self.spec["form"], seed, device, setting)
            key = "exact" if self.spec["rule"] == "exact" else f"local_{self.spec['law']}_{self.spec['form']}"
            self.rate = rates[key]; self.batch = setting["batch"]
        self.W_init = self.model.W.detach().cpu().numpy().copy()
        self.bulk = rkm.bulk_edge_mc(float(self.W_init.std()), n_v, nh)
        # persistent chains
        n_chains = setting["b_long"] if self.spec["rule"] == "exact" else self.batch
        idx = self.rng.choice(self.X.shape[0], n_chains, replace=True)
        self.x_free = self.X[idx].clone()
        self.y_free = None
        self.k = setting["k_long"] if self.spec["rule"] == "exact" else setting["k_pcd"]
        self.metrics = []; self.svals = []; self.vecs = []; self.jac_rows = []
        self.config = dict(arm=arm, spec=self.spec, nh=nh, seed=seed, steps=self.steps, every=self.every, rate=self.rate, batch=self.batch,
                           k=self.k, n_chains=n_chains, setting=setting, bulk=self.bulk, id=self.id, tag=tag,
                           temperature=getattr(getattr(self.model, "cfg", None), "temperature", None))
        jdump(self.config, self.dir / "config.json")

    # ----- one update ----------------------------------------------------------------------------------------------------
    def minibatch(self):
        idx = self.rng.choice(self.X.shape[0], self.batch, replace=False)
        return self.X[idx]

    def update(self):
        m = self.model; spec = self.spec
        if spec["model"] == "rbm":
            if spec["rule"] == "exact":
                dm = m.data_moments(self.X); ex = m.exact()
                dW = self.rate * (dm["xy"] - ex["xy"]); da = self.rate * (dm["x"] - ex["x"]); db = self.rate * (dm["y"] - ex["y"])
            else:
                xb = self.minibatch(); dm = m.data_moments(xb)
                self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
                th = torch.tanh(self.x_free @ m.W + m.b[None])
                dW = self.rate * (dm["xy"] - self.x_free.T @ th / self.x_free.shape[0]); da = self.rate * (dm["x"] - self.x_free.mean(0)); db = self.rate * (dm["y"] - th.mean(0))
            m.apply(dW, da, db); return
        T = m.cfg.temperature
        if spec["rule"] == "exact" and spec["law"] == "linear":
            gW, ga, gb = exact_gradient_linear(m, self.X)
            m.apply(self.rate * T * gW, self.rate * T * ga, self.rate * T * gb); return   # delta w = -rate [<s d^2>_d - <s d^2>_m]
        if spec["rule"] == "exact":
            xb = self.minibatch()
            gd = m.dE_dw_data_grid(xb)
            self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
            gm = m.dE_dw_from_samples(self.x_free, self.y_free)
            m.apply(-self.rate * (gd["w"] - gm["w"]), -self.rate * (gd["a"] - gm["a"]), -self.rate * (gd["b"] - gm["b"])); return
        # the local rule: the squared-drop contrast of sampled states
        xb = self.minibatch(); yd = m.data_hidden(xb, self.gen)
        sd = m.pair_stats_from_samples(xb, yd)
        self.x_free, self.y_free = m.gibbs(self.x_free, self.k, self.gen)
        sf = m.pair_stats_from_samples(self.x_free, self.y_free)
        s = m.sgn(m.W); sa, sb = m.sgn(m.a), m.sgn(m.b)
        m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), -self.rate * sa * (sd["da2"] - sf["da2"]), -self.rate * sb * (sd["db2"] - sf["db2"]))

    # ----- observables ---------------------------------------------------------------------------------------------------
    def learning_rate_along(self, U, Vt, k, eps_rel=1e-3):
        """lambda_alpha = d/d eps [Phi(W + eps P_alpha) - Phi(W)] : P_alpha, central differences on the deterministic
        exact-statistics update map (linear thermal arms: the Gaussian; RBM arms: the enumeration); None for other arms."""
        spec = self.spec; m = self.model
        if spec["model"] == "rkm" and (spec["law"] != "linear" or spec["form"] != "thermal"):
            return [float("nan")] * k
        W0 = m.W.clone(); eps = eps_rel * float(W0.std())
        out = []
        for al in range(k):
            P = torch.tensor(np.outer(U[:, al], Vt[al]), device=self.device, dtype=W0.dtype)
            vals = []
            for sgn in (+1, -1):
                m.W = W0 + sgn * eps * P
                if spec["model"] == "rbm":
                    dm = m.data_moments(self.X); ex = m.exact(); dW = self.rate * (dm["xy"] - ex["xy"])
                else:
                    gW, _, _ = exact_gradient_linear(m, self.X); dW = self.rate * m.cfg.temperature * gW
                vals.append(float((dW * P).sum()))
            out.append((vals[0] - vals[1]) / (2 * eps))
        m.W = W0
        return out

    def exact_update(self):
        """The deterministic exact-statistics update dW(W) of the exact arms (the Gaussian or the enumeration map), as a tensor."""
        m = self.model
        if self.spec["model"] == "rbm":
            dm = m.data_moments(self.X); ex = m.exact(); return self.rate * (dm["xy"] - ex["xy"])
        gW, _, _ = exact_gradient_linear(m, self.X); return self.rate * m.cfg.temperature * gW

    def learning_jacobian_spectrum(self, eps_rel=1e-3):
        """Eigenvalues of d(dW)/dW (the learning map's Jacobian on the coupling block, N_v N_h square) by central finite
        differences on the exact map; returns the sorted real parts, the count above zero (unstable directions) and the
        slowest relaxation time 1 / |lambda| over the stable ones. Exact arms only, N_h <= 40."""
        m = self.model; W0 = m.W.clone(); n = W0.numel(); eps = eps_rel * float(W0.std())
        J = torch.zeros(n, n, dtype=torch.float64)
        for q in range(n):
            E = torch.zeros_like(W0).reshape(-1); E[q] = eps; E = E.reshape(W0.shape)
            m.W = W0 + E; dp = self.exact_update().double().reshape(-1)
            m.W = W0 - E; dm_ = self.exact_update().double().reshape(-1)
            J[:, q] = (dp - dm_).cpu() / (2 * eps)
        m.W = W0
        ev = torch.linalg.eigvals(J).real.cpu().numpy(); ev = np.sort(ev)[::-1]
        stable = ev[ev < 0]
        return dict(eig_top=ev[:8].tolist(), n_unstable=int((ev > 1e-12).sum()), tau_slowest=float(1 / abs(stable[0])) if stable.size else float("inf"),
                    eig_min=float(ev[-1]))

    def chi_and_tau(self, U, k):
        """Free-chain magnetizations along the first k left singular vectors at the current parameters: chi_alpha = N_v var(m_alpha)
        over all chains and sweeps after a burn-in of a quarter, and the integrated autocorrelation time over sweeps (chains averaged)."""
        m = self.model; S = self.setting; B = S["chi_chains"]; n = S["chi_sweeps"]
        gen = torch.Generator(device=self.device).manual_seed(777 + self.seed)
        idx = self.rng.choice(self.X.shape[0], B, replace=True); x = self.X[idx].clone()
        Uk = torch.tensor(U[:, :k], device=self.device, dtype=self.X.dtype)
        ms = []
        for t in range(n):
            x, _ = m.gibbs(x, 1, gen)
            ms.append(((x / self.half) @ Uk / self.n_v))
        M = torch.stack(ms).cpu().numpy()                         # (n, B, k)
        burn = n // 4
        chi = self.n_v * M[burn:].reshape(-1, k).var(0)
        tau = [rkm.integrated_autocorr(M[burn:, :, al]) for al in range(k)]
        mabs = np.abs(M[burn:].reshape(-1, k)).mean(0)
        return chi.tolist(), tau, mabs.tolist()

    def checkpoint(self, step):
        W = self.model.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W)
        kk = min(K_MODES + 2, len(Sv))
        al = rkm.alignment(U, self.modes, kk)                                     # (kk, 5): against the mean direction and the covariance eigenvectors
        alx = np.abs(U[:, :kk].T @ self.D["xi"].T / math.sqrt(self.n_v))          # against the planted patterns
        row = dict(step=step, t=time.time() - self.t0)
        for i in range(N_TRACK):
            row[f"sv{i + 1}"] = float(Sv[i]) if i < len(Sv) else float("nan")
        row["sv_median"] = float(np.median(Sv)); row["w_rms"] = float(W.std()); row["w_absmax"] = float(np.abs(W).max())
        row["live_edge"] = row["sv_median"] * self.bulk["top_over_median"]        # the bulk edge implied by the live median (a random matrix's top/median ratio)
        a_vec = self.model.a.detach().cpu().numpy(); mean_dir = self.D["mean"] / max(np.linalg.norm(self.D["mean"]), 1e-12)
        row["bias_norm"] = float(np.linalg.norm(a_vec)); row["bias_align_mean"] = float(abs(a_vec @ mean_dir) / max(np.linalg.norm(a_vec), 1e-30))
        for i in range(kk):
            row[f"best_mode_u{i + 1}"] = int(np.argmax(al[i])); row[f"align_u{i + 1}"] = float(al[i].max())
            row[f"align_xi_u{i + 1}"] = float(alx[i].max()); row[f"best_xi_u{i + 1}"] = int(np.argmax(alx[i]))
        for b in range(K_MODES + 1):                                              # per data mode (0 = the center of mass, 1..4 the covariance modes in descending order)
            col = al[:, b]; row[f"mode{b}_sv_index"] = int(np.argmax(col)); row[f"mode{b}_align"] = float(col.max())
            row[f"mode{b}_sv"] = float(Sv[int(np.argmax(col))])
        # likelihoods
        if self.spec["model"] == "rbm":
            row["loglik"] = float(self.model.loglik(self.X)); row["loglik_per_spin"] = row["loglik"] / self.n_v
        elif self.spec["law"] == "linear" and self.spec["form"] == "thermal":
            row["loglik"] = float(self.model.gaussian_loglik(self.X)); row["loglik_per_spin"] = row["loglik"] / self.n_v
        else:
            row["loglik"] = float("nan"); row["loglik_per_spin"] = float("nan")
        # the learning map's rate along the modes
        if self.spec["model"] != "rbm" or step % self.setting["chi_every"] == 0 or step == self.steps:
            lam = self.learning_rate_along(U, Vt, kk)
            for i in range(kk):
                row[f"rate_u{i + 1}"] = lam[i]
        if (self.spec["rule"] == "exact" and self.nh <= 40 and (self.spec["model"] == "rbm" or self.spec["law"] == "linear")
                and (step % self.setting["jac_every"] == 0 or step == self.steps)):
            js = self.learning_jacobian_spectrum()
            row["jac_tau_slowest"] = js["tau_slowest"]; row["jac_n_unstable"] = js["n_unstable"]; row["jac_eig_max"] = js["eig_top"][0]; row["jac_eig_min"] = js["eig_min"]
            self.jac_rows.append(dict(step=step, **js))
        if step % self.setting["chi_every"] == 0 or step == self.steps:
            chi, tau, mabs = self.chi_and_tau(U, kk)
            for i in range(kk):
                row[f"chi_u{i + 1}"] = chi[i]; row[f"tau_u{i + 1}"] = tau[i]; row[f"mabs_u{i + 1}"] = mabs[i]
        self.metrics.append(row); self.svals.append(Sv.copy()); self.vecs.append(U[:, :kk].copy())
        return row

    def save(self):
        import csv
        keys = sorted({k for r in self.metrics for k in r}, key=lambda s: (s != "step", s))
        with open(self.dir / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in self.metrics:
                w.writerow({k: r.get(k, "") for k in keys})
        if self.jac_rows:
            jdump(self.jac_rows, self.dir / "learning_jacobian.json")
        np.savez(self.dir / "spectra.npz", steps=np.array([r["step"] for r in self.metrics]), svals=np.array(self.svals), vecs=np.array(self.vecs),
                 W_final=self.model.W.detach().cpu().numpy(), W_init=self.W_init, a=self.model.a.detach().cpu().numpy(), b=self.model.b.detach().cpu().numpy())

    def train(self):
        self.t0 = time.time()
        log(self.dir, f"start {self.id} rate {self.rate:.4g} steps {self.steps} batch {self.batch} k {self.k} device {self.device}")
        r = self.checkpoint(0); log(self.dir, f"step 0 sv1 {r['sv1']:.4g} sv2 {r['sv2']:.4g} bulk99 {self.bulk['q99']:.4g} loglik {r['loglik']:.4g}")
        for step in range(1, self.steps + 1):
            t_u = time.time(); self.update()
            if self.duty < 1.0 and self.device != "cpu":
                if self.device.startswith("cuda"):
                    torch.cuda.synchronize()
                time.sleep((time.time() - t_u) * (1.0 / self.duty - 1.0))
            if step % self.every == 0 or step == self.steps:
                r = self.checkpoint(step)
                if step % (self.every * 10) == 0 or step == self.steps:
                    log(self.dir, f"step {step} sv {r['sv1']:.4g} {r['sv2']:.4g} {r['sv3']:.4g} {r['sv4']:.4g} {r['sv5']:.4g} med {r['sv_median']:.4g} "
                                  f"align {r['align_u1']:.2f} {r['align_u2']:.2f} {r['align_u3']:.2f} {r['align_u4']:.2f} loglik {r['loglik_per_spin']:.5g} "
                                  f"rate_u1 {r.get('rate_u1', float('nan')):.3g} {time.time() - self.t0:.0f}s")
                    self.save()
        self.save()
        log(self.dir, f"done {self.id} {time.time() - self.t0:.0f}s")


# ---------------------------------------------------------------------------------------------------------------------
# sizing and declaration
# ---------------------------------------------------------------------------------------------------------------------
def rates_path():
    return ROOT / "sized_rates.json"


def get_rates():
    return jload(rates_path()) if rates_path().exists() else None


def pilot_departures(r, margin=1.3, align_min=0.8):
    """Per covariance mode 0..3: the first checkpoint step where the mode's singular value exceeds `margin` x the live bulk edge
    with alignment above align_min (the declared departure criterion, without the hold)."""
    steps = np.array([m["step"] for m in r.metrics]); out = []
    for b in range(5):
        sv = np.array([m[f"mode{b}_sv"] for m in r.metrics]); al = np.array([m[f"mode{b}_align"] for m in r.metrics])
        edge = np.array([m["live_edge"] for m in r.metrics])
        ok = np.where((sv > margin * edge) & (al > align_min))[0]
        out.append(int(steps[ok[0]]) if ok.size else None)
    return out


def cmd_size(a):
    """Rate pilot on the exact linear arm (nh 20, seed 0): the per-update gain is -rate [<s d^2>_d - <s d^2>_m]; with the Gaussian
    model the first mode's departure time scales as 1/rate, so one pilot at a trial rate sets the rate for the declared departure
    fraction. Then the update-ratio sizing of the nonlinear local rules and the exact nonlinear weights against the linear rule's."""
    device = a.device; S = SETTING
    out = dict(pilot_rate=a.rate, target_first_departure_frac=a.frac, steps=S["steps"])
    rates = dict(exact=a.rate, rbm=a.rbm_rate, local_linear_thermal=a.rate, local_linear_binarized=a.rate)
    jdump(rates, rates_path())
    r = Run("tlin_exact", 20, 0, device, S, rates, steps=a.pilot_steps, tag="pilot", every=max(a.pilot_steps // 200, 1), duty=a.duty)
    r.train()
    dep = pilot_departures(r); out["pilot_departures_at_rate"] = dep
    first = dep[0]
    if first:
        rate_exact = a.rate * first / (a.frac * S["steps"])
    else:
        rate_exact = a.rate
    out["rate_exact"] = rate_exact
    # the RBM pilot the same way
    rates["rbm"] = a.rbm_rate
    rr = Run("rbm_exact", 20, 0, device, S, rates, steps=a.pilot_steps, tag="pilot", every=max(a.pilot_steps // 200, 1), duty=a.duty); rr.train()
    dep = pilot_departures(rr); out["rbm_pilot_departures"] = dep
    rate_rbm = a.rbm_rate * dep[0] / (a.frac * S["steps"]) if dep[0] else a.rbm_rate
    out["rate_rbm"] = rate_rbm
    # update-ratio sizing of the nonlinear local rules: mean |s d^2| contrast vs mean |dE/dw| contrast at the init (nh 20, seed 0)
    ratios = {}
    for law in ("nmos", "schottky"):
        m = make_rkm(law, S["n_v"], 20, "thermal", 0, device, S)
        X = torch.tensor(get_data()["spins"] * 0.5 * S["v0"], device=device, dtype=torch.float64)
        gen = torch.Generator(device=device).manual_seed(5)
        xb = X[:S["batch"]]; yd = m.data_hidden(xb, gen)
        xf, yf = m.gibbs(X[S["batch"]:2 * S["batch"]].clone(), 20, gen)
        sd = m.pair_stats_from_samples(xb, yd); sf = m.pair_stats_from_samples(xf, yf)
        loc = (sd["d2"] - sf["d2"]).abs().mean()
        gd = m.dE_dw_data_grid(xb); gm = m.dE_dw_from_samples(xf, yf)
        ex = (gd["w"] - gm["w"]).abs().mean()
        # the linear law's own contrast at the same init for reference
        ml = make_rkm("linear", S["n_v"], 20, "thermal", 0, device, S)
        ydl = ml.data_hidden(xb, gen); xfl, yfl = ml.gibbs(X[S["batch"]:2 * S["batch"]].clone(), 20, gen)
        lin = (ml.pair_stats_from_samples(xb, ydl)["d2"] - ml.pair_stats_from_samples(xfl, yfl)["d2"]).abs().mean()
        ratios[law] = dict(local_mean_abs=float(loc), exact_mean_abs=float(ex), linear_mean_abs=float(lin))
        rates[f"local_{law}_thermal"] = rate_exact * float(lin / loc)
        rates[f"local_{law}_binarized"] = rate_exact * float(lin / loc)
        rates[f"exact_{law}"] = rate_exact * float(lin / ex)
    out["update_ratios"] = ratios
    rates["exact"] = rate_exact; rates["rbm"] = rate_rbm
    rates["local_linear_thermal"] = rate_exact; rates["local_linear_binarized"] = rate_exact
    jdump(rates, rates_path()); out["rates"] = rates
    jdump(out, ROOT / "sizing.json")
    print(json.dumps(out, indent=1))


def cmd_declare(a):
    rates = get_rates()
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm", setting=SETTING, rates=rates,
        construction=dict(
            circuit="the twin bipartite network of Guzman, Ciarella and Liu (arXiv 2509.15842) with complementary node pairs at the levels 0 and v0, signed couplings through the k+/k- branch selection (two identical device edges per coupling carrying opposite drops), bias pairs to the rails, a leak g_leak to ground at every node; clln_edges/rkm.py",
            forms=dict(thermal="ideal complement ties, a noise source on every free node, p(x, y) = exp(-E/T)/Z with E the twin network's co-content; block Gibbs with exact one-dimensional grid conditionals (closed form for the linear law); T set by the hidden node's thermal std at the init = noise_frac x v0/2",
                       binarized="the paper's form as written: deterministic relaxation of a layer to its KCL solution, a Gaussian comparator threshold of variance (v0/2)^2 / (beta N_other), the pair re-set to the binary levels; PCD-1"),
            laws=dict(linear="I = g d; the knob is the conductance (S)",
                      nmos="ALD1106 Level-1 channel (cells/mos_lvl1.mos1_channel), gate at the terminal midpoint plus theta (odd law, linear with conductance beta_lin (theta - vto) up to the drop 2 (theta - vto), quadratic beyond, beta d^2/8 at zero overdrive), body effect off (gamma 0), the card's rd and rs; coupling coordinate w = s beta_lin (theta - vto)",
                      schottky="the OnSemi 1N5817 card (IS 31.7 uA, N 1.373, RS 0.051) in series with that channel with the gate at the source terminal b plus theta (the programme's drop-only cell A wiring), no simulator shunts; the same coupling coordinate"),
            rules=dict(local="delta w_ij = -gamma s_ij [<d_ij^2>_data - <d_ij^2>_free], d_ij = x_i - s_ij y_j the device's own drop, one thermal (or binarized) hidden sample per data row, a minibatch of `batch` rows, persistent free chains of `batch` rows with k_pcd sweeps per update (PCD-1); on binarized states this is the paper's product rule (checks.json paper_rule_is_product_rule)",
                       exact="delta w = -eta [<dE/dw>_data - <dE/dw>_free] with dE/dw = s dcalF/dtheta / beta_lin from the law's table (s d^2 for the linear law); linear thermal: full-batch data moments and the exact Gaussian model moments (deterministic gradient ascent on the exact log-likelihood); nonlinear thermal: the hidden layer integrated exactly on the grid for the data phase, b_long persistent chains with k_long sweeps per update for the free phase (the converged-sampler control, not the partition function)",
                       rbm="the +-1 RBM E = -x W y - a x - b y; exact gradient by enumeration of the 2^N_v visible states (rbm_exact) and PCD-1 with the mean-field hidden data term (rbm_pcd)"),
            init="W ~ N(0, sigma0^2) i.i.d., biases 0; the bulk edge of the init by Monte Carlo (bulk_edge_mc: 200 draws, the 99th percentile of the top singular value) and the Marchenko-Pastur limit sigma0 (sqrt N_v + sqrt N_h)",
            knob_box="|w| <= 8e-3 S (theta <= 8 V), the RBM |w| <= 10",
        ),
        data=dict(generator="rkm.PlantedData", description="N_v = 20 binary +-1 patterns: x = c_0 xi_0 + sum_{a=1..3} c_a z_a xi_a + noise eps, xi orthonormal directions scaled to unit rms (random orthogonal basis, seed 0), z random signs, s = sign(x); c = (0.6, 0.5, 0.35, 0.25), noise 0.6, 10000 rows; the data modes are the eigenvectors of the second-moment matrix <s s^T> (mode 0 the center of mass), data/data_report.json"),
        observables=dict(
            singular_values="the SVD of W at every checkpoint (every `every` updates): sv1..sv8, the median, the first K+2 left vectors (spectra.npz)",
            departure="data mode beta (0 = the center of mass = the data mean direction, 1..4 = the eigenvectors of the data covariance in descending order) has departed at the first checkpoint where the singular value of the left singular vector best aligned with it exceeds 1.3 x the LIVE bulk edge (the median singular value times a random matrix's top-over-median ratio for the shape, bulk_edge_mc) AND that alignment is above 0.8, held for the next 5 checkpoints; the width = checkpoints between 10 and 90 percent of the rise above the edge to the plateau (the median of the last tenth). The init bulk's 99th percentile is recorded beside it. The thermal RKM carries the mean on its bias edges (the pilot: bias_align_mean 0.93 to 0.97 within 300 updates), the RBM in its coupling matrix (the pilot: the top singular vector is the mean direction), so mode 0 is reported separately from the coupling cascade over modes 1 to 3 (mode 4 is the first bulk eigenvalue, the negative control)",
            alignment="|u_alpha . e_beta| against the mean direction and the covariance eigenvectors (modes), and against the planted patterns (align_xi)",
            likelihood="exact Gaussian log-likelihood of the data (thermal linear), exact RBM log-likelihood (enumeration); none for the binarized form and the nonlinear laws",
            slowing_learning="(a) lambda_alpha(t) = the rate of the deterministic exact-statistics update map along the rank-one direction u_alpha v_alpha^T by central differences (eps 1e-3 of the rms coupling), tau_alpha = 1/|lambda_alpha|, at every checkpoint on the linear thermal arms and at the chi checkpoints on the RBM arms; (b) the full Jacobian spectrum of the exact update map on the coupling block (N_v N_h square, central differences) at every jac_every updates on the exact arms with N_h <= 40: the number of unstable directions and the slowest stable relaxation time 1/|lambda|; critical slowing of the learning = the slowest time peaking (an eigenvalue crossing zero) at a departure; not available on the sampled nonlinear arms (declared)",
            slowing_sampler="at every chi_every updates: chi_alpha = N_v var(m_alpha) and the integrated autocorrelation time of m_alpha (Sokal window) over chi_sweeps sweeps of chi_chains free chains at fixed parameters, m_alpha = (1/N_v) sum_i u_alpha,i x_i/(v0/2) (the Bachtis susceptibility and critical slowing of the sampler); on every arm",
            finite_size="the sizes per arm in setting.sizes; the quantities compared across N_h: the departure times, the widths, the peak tau, the chi profiles against the singular value",
        ),
        predictions=dict(
            tlin_exact="the solvable case: the modes depart in the order of the data's second-moment eigenvalues (mode 0 the center of mass first, then 1, 2, 3) at times separated by the gaps; each departure is an instability of the linear dynamics (lambda crossing zero from below, tau peaking at the departure), the saddle-to-saddle cascade of a linear network; chi finite at every size (the Gaussian is log-concave: no divergence), tau_sampler finite; the times independent of N_h at fixed rate to within 20 percent, the widths not narrowing with N_h",
            tlin_local="the same order and times within 30 percent (the rule is the exact gradient in expectation; PCD-1 bias and sampling noise); the bulk kept alive by the noise (sv_median 1.5 to 3x the exact arm's); the number of departed modes equal (4) at every size, possibly 3 at the largest noise",
            paper="the binarized circuit behaves as an RBM: the same order; the departures sharper than the thermal form's in the sense that chi along a departed mode grows 3x or more above its pre-departure value and the sampler's tau grows at the departure (the Bachtis signature); the first departure of the center-of-mass mode without a divergence (a field), the later ones with a chi peak",
            rbm="the Bachtis cascade: the order of the data eigenvalues, chi peaking at each departure, the peak growing with N_h (at least 1.5x from 10 to 80), tau_sampler peaking at the departures; rbm_pcd the same within 30 percent in time",
            nonlinear="the order unchanged; the nMOS (saturating, superlinear) law shifts the departure times by at most 2x and does not sharpen them; the Schottky (rectifying) law, symmetrized by the twins, the same; neither produces a chi divergence (log-concave measures); the local rule's realized modes 3 to 4 of 4",
            overturn="a chi peak in the thermal arms growing with N_h, or departures in the thermal arms that sharpen with N_h, would overturn the log-concavity reading; no departures at all in the binarized or RBM arms at the sized rates would mean the sizing, not the physics",
        ),
        budget=dict(hours=72, declared_rows="tlin_exact, tlin_local, paper, rbm_exact, rbm_pcd at N_h 10, 20, 40, 80 x seeds 0, 1, 2; tnmos_local at N_h 20, 40 x 3 seeds; tnmos_exact at N_h 20 x 3 seeds; tsch_local and tsch_exact at N_h 20 x 3 seeds (queue_list.txt); extras if the budget allows: tnmos_exact N_h 40 seed 0, tnmos_local N_h 80 x 3, tsch_local N_h 40 seed 0",
                    cut_order=["the extras", "tsch_exact seeds 1, 2", "tnmos_exact seeds 1, 2", "the N_h 80 size of the linear arms"],
                    pilot_costs="per update on the shared GPU: linear and paper arms 1.2 ms, tnmos_local 26 ms (N_h 20) and 148 ms (N_h 80), tnmos_exact 104 ms (N_h 20), tsch_local 26 ms, rbm_exact (float32 enumeration) about 10 ms; the chi side-chain 5 s (N_h 20) to 30 s (N_h 80) on the grid laws",
                    compute="one GPU process at a time beside the teacher-student scout, CPU threads on cores 12, 13, 28, 29; the grid-law and rbm_exact arms keep a duty cycle (0.4 and 0.3 of wall time busy, `--duty`) so the peer's slowdown stays under 1.5x; the peer's pace is read from its log at every launch (peer_checks.jsonl)"),
        sizing="sizing.json: the exact linear arm's pilot at 2e-5 S/V^2 departed its first coupling mode at update 1020 of 3000 (live-edge criterion), so the rate for a first departure at 8 percent of 20000 updates is 1.275e-5; the RBM pilot at 2e-4 departed its first mode (the mean) at 1275, rate 1.59e-4; the local rules at the exact rate times the update-ratio (nmos 1.02, schottky 1.84), the exact nonlinear weights at the exact rate times linear/exact mean |update| (nmos 1.19, schottky 8.7)",
        amendments=[],
    )
    jdump(d, ROOT / "declared.json"); print("declared", ROOT / "declared.json")


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    d.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note, applies_to=a.applies_to))
    jdump(d, ROOT / "declared.json"); print("amended")


def cmd_run(a):
    rates = get_rates(); assert rates, "size first"
    r = Run(a.arm, a.nh, a.seed, a.device, SETTING, rates, steps=a.steps, tag=a.tag, every=a.every, duty=a.duty)
    if (r.dir / "metrics.csv").exists() and not a.fresh and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read():
        print("exists", r.id); return
    r.train()


def cmd_queue(a):
    S = SETTING; rows = []
    for arm in a.arms:
        key = ARMS[arm]["law"] if ARMS[arm]["model"] == "rkm" else "rbm"
        key = "linear" if key == "linear" and ARMS[arm]["form"] == "thermal" else ("paper" if key == "linear" else key)
        for nh in S["sizes"][key]:
            for s in S["seeds"]:
                rows.append(f"{arm} {nh} {s}")
    print("\n".join(rows))


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def load_run(d):
    import csv
    rows = list(csv.DictReader(open(d / "metrics.csv")))
    M = {k: np.array([float(r[k]) if r[k] not in ("", None) else np.nan for r in rows]) for k in rows[0]}
    cfg = jload(d / "config.json")
    return M, cfg


def departures(M, cfg, margin=1.3, align_min=0.8, hold=5):
    """Per data mode (0 the center of mass, 1..4 the covariance modes): the departure step (the first checkpoint where the mode's
    singular value exceeds `margin` x the LIVE bulk edge with alignment above align_min, held for `hold` checkpoints), the singular
    value at the end, the width (checkpoints 10 to 90 percent of the rise above the edge), the learning-map rate and the
    susceptibility near the departure."""
    steps = M["step"]; out = {}
    edge_live = M["live_edge"]
    for b in range(K_MODES + 1):
        sv = M[f"mode{b}_sv"]; al = M[f"mode{b}_align"]
        edge = margin * edge_live
        ok = (sv > edge) & (al > align_min)
        dep = None
        for i in range(len(ok)):
            if ok[i] and ok[i:i + hold].all():
                dep = i; break
        res = dict(departed=dep is not None, step=int(steps[dep]) if dep is not None else None, sv_end=float(sv[-1]), align_end=float(al[-1]),
                   edge_end=float(edge[-1]), ratio_end=float(sv[-1] / edge_live[-1]))
        if dep is not None:
            plateau = float(np.nanmedian(sv[-max(3, len(sv) // 10):]))
            e0 = float(edge[dep]); rise = plateau - e0
            if rise > 0:
                lo = np.where(sv >= e0 + 0.1 * rise)[0]; hi = np.where(sv >= e0 + 0.9 * rise)[0]
                res["t10"] = int(steps[lo[0]]) if lo.size else None; res["t90"] = int(steps[hi[0]]) if hi.size else None
                res["width"] = (res["t90"] - res["t10"]) if (lo.size and hi.size) else None
            res["plateau"] = plateau
        # the learning rate along the mode's singular direction at the departure: the sv index of the mode at that checkpoint
        if dep is not None:
            idx = int(M[f"mode{b}_sv_index"][dep]) + 1
            if f"rate_u{idx}" in M:
                lam = M[f"rate_u{idx}"]
                res["rate_at_departure"] = float(lam[dep])
                win = slice(max(0, dep - 10), min(len(lam), dep + 10))
                res["tau_peak_near_departure"] = float(np.nanmax(1 / np.abs(lam[win]) )) if np.isfinite(lam[win]).any() else None
                res["rate_min_abs_near_departure"] = float(np.nanmin(np.abs(lam[win]))) if np.isfinite(lam[win]).any() else None
            if f"chi_u{idx}" in M:
                chi = M[f"chi_u{idx}"]; tau = M[f"tau_u{idx}"]
                fin = np.isfinite(chi)
                if fin.any():
                    res["chi_max"] = float(np.nanmax(chi)); res["chi_at_step_max"] = int(steps[np.nanargmax(chi)])
                    res["chi_end"] = float(chi[fin][-1]); res["tau_sampler_max"] = float(np.nanmax(tau)); res["tau_sampler_end"] = float(tau[fin][-1])
                    pre = chi[fin & (steps < steps[dep])]
                    res["chi_pre"] = float(pre[-1]) if pre.size else None
        out[str(b)] = res
    return out


def cmd_analyze(a):
    runs = sorted((ROOT / "runs").glob("*/metrics.csv"))
    res = {}
    for p in runs:
        d = p.parent
        if "pilot" in d.name:
            continue
        try:
            M, cfg = load_run(d)
        except Exception as e:
            print("skip", d.name, e); continue
        dep = departures(M, cfg)
        order = sorted([(v["step"], b) for b, v in dep.items() if v["departed"]])
        res[d.name] = dict(arm=cfg["arm"], nh=cfg["nh"], seed=cfg["seed"], steps=int(M["step"][-1]), departures=dep,
                           order=[b for _, b in order], n_departed=len(order), loglik_end=float(M["loglik_per_spin"][-1]) if "loglik_per_spin" in M else None,
                           sv_median_end=float(M["sv_median"][-1]), sv1_end=float(M["sv1"][-1]), bulk_q99=cfg["bulk"]["q99"],
                           done="done" in open(d / "log.txt").read())
    jdump(res, ROOT / "analysis.json")
    # tables: per arm and size, mean over seeds of departure steps and widths and chi
    lines = ["# RKM cascade: departures by arm and hidden size (analysis.json)", "",
             "| arm | N_h | seeds | n departed (mean) | order (seed 0; m = mean, 1..4 covariance modes) | t_dep modes m,1,2,3 (mean steps) | width modes 1..3 (mean) | tau_learn peak modes 1..3 | chi_max modes 1..3 | tau_sampler max modes 1..3 | loglik/spin end |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for k, v in res.items():
        groups.setdefault((v["arm"], v["nh"]), []).append(v)
    def mean_of(vals):
        vals = [x for x in vals if x is not None and np.isfinite(x)]
        return f"{np.mean(vals):.3g}" if vals else "-"
    for (arm, nh), vs in sorted(groups.items(), key=lambda kv: (list(ARMS).index(kv[0][0]), kv[0][1])):
        tdep = " / ".join(mean_of([v["departures"][str(b)]["step"] for v in vs]) for b in range(4))
        wid = " / ".join(mean_of([v["departures"][str(b)].get("width") for v in vs]) for b in range(1, 4))
        tl = " / ".join(mean_of([v["departures"][str(b)].get("tau_peak_near_departure") for v in vs]) for b in range(1, 4))
        cm = " / ".join(mean_of([v["departures"][str(b)].get("chi_max") for v in vs]) for b in range(1, 4))
        ts = " / ".join(mean_of([v["departures"][str(b)].get("tau_sampler_max") for v in vs]) for b in range(1, 4))
        s0 = [v for v in vs if v["seed"] == 0]
        lines.append(f"| {arm} | {nh} | {len(vs)} | {np.mean([v['n_departed'] for v in vs]):.2f} | {' '.join('m' if b == '0' else b for b in s0[0]['order']) if s0 else '-'} | {tdep} | {wid} | {tl} | {cm} | {ts} | {mean_of([v['loglik_end'] for v in vs])} |")
    (ROOT / "tables.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    runs = {p.parent.name: p.parent for p in sorted((ROOT / "runs").glob("*/metrics.csv")) if "pilot" not in p.parent.name}
    arms = a.arms or list(ARMS)
    for arm in arms:
        sel = {k: v for k, v in runs.items() if k.startswith(arm + "_nh")}
        if not sel:
            continue
        sizes = sorted({jload(v / "config.json")["nh"] for v in sel.values()})
        fig, ax = plt.subplots(len(sizes), 4, figsize=(18, 3.2 * len(sizes)), squeeze=False)
        for r, nh in enumerate(sizes):
            d = next(v for k, v in sel.items() if k == run_id(arm, nh, 0)) if run_id(arm, nh, 0) in sel else next(v for k, v in sel.items() if jload(v / "config.json")["nh"] == nh)
            M, cfg = load_run(d); st = M["step"]
            for i in range(N_TRACK):
                ax[r, 0].plot(st, M[f"sv{i + 1}"], lw=1)
            ax[r, 0].axhline(cfg["bulk"]["q99"], color="k", ls="--", lw=0.8); ax[r, 0].set_ylabel(f"N_h {nh}\nsingular values"); ax[r, 0].set_yscale("log")
            for b in range(K_MODES + 1):
                ax[r, 1].plot(st, M[f"mode{b}_align"], label="mean" if b == 0 else f"cov mode {b}")
            ax[r, 0].plot(st, M["live_edge"], "k:", lw=1)
            ax[r, 1].set_ylabel("alignment with data mode"); ax[r, 1].legend(fontsize=7)
            for i in range(K_MODES + 1):
                if f"rate_u{i + 1}" in M and np.isfinite(M[f"rate_u{i + 1}"]).any():
                    fin = np.isfinite(M[f"rate_u{i + 1}"]); ax[r, 2].plot(st[fin], M[f"rate_u{i + 1}"][fin], label=f"u{i + 1}")
            ax[r, 2].axhline(0, color="k", lw=0.5); ax[r, 2].set_ylabel("learning-map rate along u_alpha"); ax[r, 2].legend(fontsize=7)
            for i in range(K_MODES + 1):
                if f"chi_u{i + 1}" in M:
                    fin = np.isfinite(M[f"chi_u{i + 1}"])
                    ax[r, 3].plot(st[fin], M[f"chi_u{i + 1}"][fin], "o-", ms=3, label=f"chi u{i + 1}")
            ax[r, 3].set_ylabel("chi = N_v var(m)"); ax[r, 3].legend(fontsize=7); ax[r, 3].set_yscale("log")
            if "loglik_per_spin" in M and np.isfinite(M["loglik_per_spin"]).any():
                ax2 = ax[r, 1].twinx(); ax2.plot(st, M["loglik_per_spin"], "k:", lw=0.8); ax2.set_ylabel("loglik / spin")
        for c in range(4):
            ax[-1, c].set_xlabel("update")
        fig.suptitle(f"{arm}: seed 0 at each size"); fig.tight_layout(); fig.savefig(ROOT / "figures" / f"{arm}.png", dpi=110); plt.close(fig)
        print("wrote", arm)


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_agent",
             task="clln-edges E4 Q4 (task clln-e4-rkm): the Restricted Kirchhoff Machine on the lockstep cells, the Bachtis cascade; one small GPU process at a time, CPU threads on cores 12, 13, 28, 29, no ngspice lanes",
             proc_pattern="e4_rkm.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0 if a.zero else int(a.gpu),
                        gpu_note="none" if (a.zero or int(a.gpu) == 0) else "one float64 process (N_v 20, N_h <= 80 bipartite twin network, grid conditionals), launch-bound, beside the teacher-student scout"),
             granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[],
             marginal_utility="DONE, no processes" if a.zero else "one GPU slot shared with the teacher-student scout at up to 1.5x mutual slowdown; nothing else helps")
    jdump(d, COORD); print("wrote", COORD)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--device", default="cpu"); p.add_argument("--threads", type=int, default=2)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tables"); sub.add_parser("data"); sub.add_parser("check"); sub.add_parser("declare")
    s = sub.add_parser("size"); s.add_argument("--rate", type=float, default=0.02); s.add_argument("--rbm-rate", type=float, default=0.02)
    s.add_argument("--frac", type=float, default=0.08); s.add_argument("--pilot-steps", type=int, default=4000); s.add_argument("--duty", type=float, default=0.3)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--arm", required=True, choices=list(ARMS)); s.add_argument("--nh", type=int, required=True); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true")
    s.add_argument("--duty", type=float, default=1.0)
    s = sub.add_parser("queue"); s.add_argument("--arms", nargs="+", default=list(ARMS)[:9])
    sub.add_parser("analyze")
    s = sub.add_parser("figures"); s.add_argument("--arms", nargs="*")
    s = sub.add_parser("summary"); s.add_argument("--nh", type=int, default=40)
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=2); s.add_argument("--gpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    globals()[f"cmd_{a.cmd}"](a)



# ---------------------------------------------------------------------------------------------------------------------
# summary: per-mode susceptibility profiles, the cascade and finite-size figures (task clln-e4-rkm Part 4)
# ---------------------------------------------------------------------------------------------------------------------
def mode_series(M, b, key):
    """The series of `key` (chi, tau, mabs) along data mode b: the column of the singular vector best aligned with the mode at
    each checkpoint (mode{b}_sv_index), NaN where the quantity was not evaluated."""
    idx = M[f"mode{b}_sv_index"].astype(int) + 1
    out = np.full(len(idx), np.nan)
    for t, i in enumerate(idx):
        col = f"{key}_u{i}"
        if col in M:
            out[t] = M[col][t]
    return out


def chi_profile(M, dep_step):
    """Peak statistics of a chi series: baseline (the first finite value), max, the step of the max, the end value, the ratio
    max / baseline and the position of the max relative to the departure step."""
    st = M["step"]
    def prof(series):
        fin = np.isfinite(series)
        if not fin.any():
            return None
        s0 = float(series[fin][0]); smax = float(np.nanmax(series)); tmax = int(st[np.nanargmax(series)]); send = float(series[fin][-1])
        return dict(base=s0, max=smax, step_max=tmax, end=send, ratio_max_over_base=smax / s0 if s0 > 0 else None,
                    step_max_minus_departure=(tmax - dep_step) if dep_step is not None else None)
    return prof


def cmd_summary(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json") if (ROOT / "analysis.json").exists() else {}
    runs = {p.parent.name: p.parent for p in sorted((ROOT / "runs").glob("*/metrics.csv")) if "pilot" not in p.parent.name and "bench" not in p.parent.name}
    summary = {}
    D = get_data(); spins = D["spins"]; C = np.cov(spins.T); n_v = spins.shape[1]
    mean_dir = D["mean"] / np.linalg.norm(D["mean"])
    dmodes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :K_MODES]], 1)
    chi_data = [float(dmodes[:, b] @ C @ dmodes[:, b] / n_v) for b in range(K_MODES + 1)]     # N_v var(m) of the data along each mode
    for name, d in runs.items():
        try:
            M, cfg = load_run(d)
        except Exception:
            continue
        if "done" not in open(d / "log.txt").read():
            continue
        dep = departures(M, cfg)
        modes = {}
        for b in range(K_MODES + 1):
            dstep = dep[str(b)]["step"]
            chi = mode_series(M, b, "chi"); tau = mode_series(M, b, "tau"); mabs = mode_series(M, b, "mabs")
            pc = chi_profile(M, dstep)(chi); pt = chi_profile(M, dstep)(tau); pm = chi_profile(M, dstep)(mabs)
            if pc:
                pc["chi_data"] = chi_data[b]; pc["max_over_data"] = pc["max"] / chi_data[b]; pc["end_over_data"] = pc["end"] / chi_data[b]
                i_max = int(np.argmin(np.abs(M["step"] - pc["step_max"])))
                pc["sv_at_max"] = float(M[f"mode{b}_sv"][i_max]); pc["sv_over_edge_at_max"] = float(M[f"mode{b}_sv"][i_max] / M["live_edge"][i_max])
                pc["is_peak"] = bool(pc["max"] > 1.15 * pc["end"] and pc["max"] > 1.15 * pc["base"])
                # the chi half-rise: the first chi checkpoint above the midpoint of base and max (when max is at least 1.3 x base), and
                # the mode's singular value there (absolute and over the live edge): the control parameter at the ordering (Bachtis's w_c)
                fin = np.isfinite(chi)
                if pc["max"] > 1.3 * pc["base"]:
                    half = 0.5 * (pc["base"] + pc["max"]); idx = np.where(fin & (chi > half))[0]
                    if idx.size:
                        i_h = int(idx[0]); pc["step_half"] = int(M["step"][i_h]); pc["sv_at_half"] = float(M[f"mode{b}_sv"][i_h])
                        pc["sv_over_edge_at_half"] = float(M[f"mode{b}_sv"][i_h] / M["live_edge"][i_h])
            # the alignment crossing: the first checkpoint where the mode's alignment exceeds 0.8 and stays above for 5 checkpoints (a
            # secondary, post-hoc reading of the encoding time that does not need the singular value to clear the bulk)
            al = M[f"mode{b}_align"]; cross = None
            for t in range(len(al) - 5):
                if (al[t:t + 5] > 0.8).all():
                    cross = int(M["step"][t]); break
            modes[str(b)] = dict(departure=dep[str(b)], chi=pc, tau_sampler=pt, mabs=pm, align_cross=cross, align_end=float(al[-1]))
        jac = None
        if (d / "learning_jacobian.json").exists():
            J = jload(d / "learning_jacobian.json")
            jac = dict(steps=[j["step"] for j in J], n_unstable=[j["n_unstable"] for j in J], eig_max=[j["eig_top"][0] for j in J],
                       eig_min=[j["eig_min"] for j in J])
        summary[name] = dict(arm=cfg["arm"], nh=cfg["nh"], seed=cfg["seed"], modes=modes, jacobian=jac,
                             sv_median_end=float(M["sv_median"][-1]), live_edge_end=float(M["live_edge"][-1]))
    jdump(summary, ROOT / "summary.json")
    # ---- finite-size table: per arm and N_h, the mean over seeds of the departure step, width, chi ratio and tau_sampler max per mode
    lines = ["# Finite size (summary.json): mean over seeds; modes m (center of mass), 1, 2, 3 (covariance modes)", "",
             "| arm | N_h | seeds | departed (mean of 5 tracked) | t_dep m / 1 / 2 / 3 | width 1 / 2 / 3 | chi max / chi_data m / 1 / 2 / 3 | chi end / chi_data m / 1 / 2 / 3 | chi peaked? m / 1 / 2 / 3 | sv/edge at chi max 1 / 2 / 3 | tau_sampler max m / 1 / 2 / 3 | sv_median end / live edge |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    groups = {}
    for k, v in summary.items():
        groups.setdefault((v["arm"], v["nh"]), []).append(v)
    def mean_of(vals, fmt="{:.3g}"):
        vals = [x for x in vals if x is not None and np.isfinite(x)]
        return fmt.format(np.mean(vals)) if vals else "-"
    table = {}
    for (arm, nh), vs in sorted(groups.items(), key=lambda kv: (list(ARMS).index(kv[0][0]), kv[0][1])):
        g = lambda b, f: [f(v["modes"][str(b)]) for v in vs]
        row = dict(
            n=len(vs), departed=float(np.mean([sum(v["modes"][str(b)]["departure"]["departed"] for b in range(5)) for v in vs])),
            t_dep=[mean_of(g(b, lambda m: m["departure"]["step"])) for b in range(4)],
            width=[mean_of(g(b, lambda m: m["departure"].get("width"))) for b in range(1, 4)],
            chi_ratio=[mean_of(g(b, lambda m: (m["chi"] or {}).get("max_over_data"))) for b in range(4)],
            chi_end=[mean_of(g(b, lambda m: (m["chi"] or {}).get("end_over_data"))) for b in range(4)],
            chi_peak=[mean_of(g(b, lambda m: float((m["chi"] or {}).get("is_peak", 0))), "{:.2f}") for b in range(4)],
            sv_at_max=[mean_of(g(b, lambda m: (m["chi"] or {}).get("sv_over_edge_at_max"))) for b in range(1, 4)],
            tau_max=[mean_of(g(b, lambda m: (m["tau_sampler"] or {}).get("max"))) for b in range(4)],
            svmed=mean_of([v["sv_median_end"] for v in vs]), edge=mean_of([v["live_edge_end"] for v in vs]))
        table[f"{arm}_nh{nh}"] = row
        lines.append(f"| {arm} | {nh} | {row['n']} | {row['departed']:.2f} | {' / '.join(row['t_dep'])} | {' / '.join(row['width'])} | {' / '.join(row['chi_ratio'])} | "
                     f"{' / '.join(row['chi_end'])} | {' / '.join(row['chi_peak'])} | {' / '.join(row['sv_at_max'])} | {' / '.join(row['tau_max'])} | {row['svmed']} / {row['edge']} |")
    (ROOT / "finite_size.md").write_text("\n".join(lines) + "\n"); jdump(table, ROOT / "finite_size.json")
    print("\n".join(lines))
    # ---- the ordering table: alignment crossing times and the singular value at the chi half-rise, per mode
    ol = ["# Ordering (summary.json): mean over seeds; the alignment crossing (first 5 checkpoints above 0.8) per mode, the singular value of the mode at its chi half-rise (absolute, S for the RKM, dimensionless for the RBM; and over the live edge), the end alignment", "",
          "| arm | N_h | align cross m / 1 / 2 / 3 / 4 | align end m / 1 / 2 / 3 / 4 | sv at chi half-rise m / 1 / 2 / 3 | sv/edge at chi half-rise m / 1 / 2 / 3 | step of chi half-rise m / 1 / 2 / 3 |", "|---|---|---|---|---|---|---|"]
    for (arm, nh), vs in sorted(groups.items(), key=lambda kv: (list(ARMS).index(kv[0][0]), kv[0][1])):
        g = lambda b, f: [f(v["modes"][str(b)]) for v in vs]
        ol.append(f"| {arm} | {nh} | {' / '.join(mean_of(g(b, lambda m: m['align_cross'])) for b in range(5))} | {' / '.join(mean_of(g(b, lambda m: m['align_end']), '{:.2f}') for b in range(5))} | "
                  f"{' / '.join(mean_of(g(b, lambda m: (m['chi'] or {}).get('sv_at_half'))) for b in range(4))} | {' / '.join(mean_of(g(b, lambda m: (m['chi'] or {}).get('sv_over_edge_at_half'))) for b in range(4))} | "
                  f"{' / '.join(mean_of(g(b, lambda m: (m['chi'] or {}).get('step_half'))) for b in range(4))} |")
    (ROOT / "ordering.md").write_text("\n".join(ol) + "\n"); print("\n".join(ol))
    # ---- figure: the cascade at one size per arm (the tracked modes' singular values over the live edge, and chi along each mode)
    arms = [x for x in list(ARMS) if any(k.startswith(x + "_nh") for k in runs)]
    nh_show = a.nh
    fig, ax = plt.subplots(2, len(arms), figsize=(3.6 * len(arms), 6.4), squeeze=False)
    for c, arm in enumerate(arms):
        name = run_id(arm, nh_show, 0)
        if name not in runs:
            cand = [k for k in runs if k.startswith(arm + "_nh")]
            if not cand:
                continue
            name = cand[0]
        M, cfg = load_run(runs[name]); st = M["step"]
        for b, lab in enumerate(["mean", "cov 1", "cov 2", "cov 3", "cov 4 (bulk)"]):
            ax[0, c].plot(st, M[f"mode{b}_sv"] / M["live_edge"], label=lab, lw=1.2)
            chi = mode_series(M, b, "chi"); fin = np.isfinite(chi)
            ax[1, c].plot(st[fin], chi[fin], "o-", ms=2.5, lw=1, label=lab)
        ax[0, c].axhline(1.3, color="k", ls="--", lw=0.8); ax[0, c].set_yscale("log"); ax[0, c].set_title(f"{arm}, N_h {cfg['nh']}", fontsize=9)
        ax[0, c].set_ylabel("mode singular value / live bulk edge" if c == 0 else ""); ax[1, c].set_ylabel("chi = N_v var(m) along the mode" if c == 0 else "")
        ax[1, c].set_xlabel("update"); ax[1, c].set_yscale("log")
        if c == 0:
            ax[0, c].legend(fontsize=7); ax[1, c].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"cascade_nh{nh_show}.png", dpi=120); plt.close(fig)
    # ---- figure: finite size per arm: departure steps, widths, chi max over the data's chi and the sampler's tau against N_h
    quant = [("departure step", lambda m: m["departure"]["step"]), ("width (updates, 10 to 90 percent)", lambda m: m["departure"].get("width")),
             ("chi max / the data's chi", lambda m: (m["chi"] or {}).get("max_over_data")), ("sampler tau max", lambda m: (m["tau_sampler"] or {}).get("max"))]
    fig, ax = plt.subplots(len(quant), len(arms), figsize=(3.2 * len(arms), 2.8 * len(quant)), squeeze=False)
    for c, arm in enumerate(arms):
        sizes = sorted({v["nh"] for v in summary.values() if v["arm"] == arm})
        for b, lab in enumerate(["mean", "cov 1", "cov 2", "cov 3"]):
            for q, (title, f) in enumerate(quant):
                ys, es = [], []
                for nh in sizes:
                    vals = [x for x in (f(v["modes"][str(b)]) for v in summary.values() if v["arm"] == arm and v["nh"] == nh) if x is not None and np.isfinite(x)]
                    ys.append(np.mean(vals) if vals else np.nan); es.append((np.max(vals) - np.min(vals)) / 2 if len(vals) > 1 else 0)
                ax[q, c].errorbar(sizes, ys, yerr=es, marker="o", ms=4, capsize=2, label=lab)
                ax[q, c].set_xscale("log")
                if c == 0:
                    ax[q, c].set_ylabel(title, fontsize=8)
        ax[0, c].set_title(arm, fontsize=9); ax[-1, c].set_xlabel("N_h")
    ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(ROOT / "figures" / "finite_size.png", dpi=120); plt.close(fig)
    # ---- figure: the learning Jacobian spectra of the exact arms
    jac_runs = {k: v for k, v in summary.items() if v["jacobian"]}
    if jac_runs:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for k, v in sorted(jac_runs.items()):
            if v["seed"] != 0:
                continue
            J = v["jacobian"]; lab = f"{v['arm']} N_h {v['nh']}"
            ax[0].plot(J["steps"], J["n_unstable"], "o-", ms=3, label=lab); ax[1].plot(J["steps"], J["eig_max"], "o-", ms=3, label=lab)
        ax[0].set_ylabel("unstable directions of the learning map"); ax[1].set_ylabel("largest eigenvalue (per update)"); ax[1].set_yscale("log")
        for x in ax:
            x.set_xlabel("update"); x.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "learning_jacobian.png", dpi=120); plt.close(fig)
    print("summary written")



if __name__ == "__main__":
    main()
