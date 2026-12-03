"""Task clln-e4-rkm-dressed-dynamics: does the dressed one-temperature description of the binarized Kirchhoff machine's stationary state
(docs/E4_PHASE.md Part W: pi_B = a logistic Boltzmann machine at the last-updated layer's temperature plus ONE intra-hidden coupling
c W_ref^T W_ref with c = (beta_h - beta_v) / (beta_h (1 + g))) carry the cascade's DYNAMICS, how far the first-order c holds as the temperature
ratio grows, and whether one very hot layer destroys order (the Martynec-type question) in the thread's fixed-point equations.
Derivations first: results/e4_rkm_dressed_dynamics/derivation.md. Three parts on the RKM thread's machinery:

  Part 1  a training arm `rbm_dressed` on the fss driver's `run` machinery (the disorder driver's Run, the Bachtis estimator): the matched RBM's
          init, rate, clip, minibatch, data phase and estimator protocol unchanged, the FREE phase and the estimator's chain replaced by the block
          Gibbs of the dressed one-temperature machine (the description driver's auxiliary-Gaussian sampler) with c recomputed from the current W
          at every checkpoint; the control `rbm_undressed` (c = 0). Four landed off-diagonal shapes, three seeds, against the landed rbm_t, paper
          and rbm_pcd rows (results/e4_fss_theory/landed_peaks.json; nothing re-run).
  Part 2  the split-beta probit circuit and the matched probit at (500, 500), beta_h / beta_v = 1, 2, 4, 8, 16 at the product 0.01, bare w_eff 0,
          0.8, 1.0, two seeds: the description driver's Part 1 protocol (128 chains x 900 sweeps, the F1 and F4a moment-matching fits) reading
          the fitted c against the first-order c_A and the Gaussian-level c_B.
  Part 3  the hot-layer onset in the theory driver's fixed-point equations (lambda_c(beta_h), g_max(beta_h), the circuit's beta_h^*), and four
          sampled rows at N (100, 100) on either side of each predicted boundary.

Commands (results under results/e4_rkm_dressed_dynamics/):
  declare | amend     declared.json before any row (per-shape, per-row and per-boundary numbers computed here)
  bench               the cost of a dressed training step and a chi checkpoint against rbm_t's
  run --shape S --arm A --seed k [--steps n --tag t]     one Part 1 training row
  part2 --row ID      one Part 2 row (p2_<machine>_r<ratio>_w<w>_s<seed>)
  part3 [--theory-only]   the fixed-point scan and the four sampled rows
  queue               the row lists for the two lanes (claims make them shareable)
  analyze | figures | coord | status
Compute: CPU only, one single-thread process per lane on logical cores 28 and 29 (taskset), CUDA hidden.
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges.paths import results_dir  # noqa: E402

EXP = "e4_rkm_dressed_dynamics"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_dressed_agent.json")
FSS_ROOT = results_dir("e4_fss_theory")
DESC_ROOT = results_dir("e4_rkm_description")
NONEQ_ROOT = results_dir("e4_rkm_noneq")

# Part 1: the four landed off-diagonal training shapes (N_v, N_h); the budgets and the chi cadence of the landed noneq rbm_t rows
PART1_SHAPES = {"a100": (100, 400), "b400": (400, 100), "a250": (250, 1000), "b1000": (1000, 250)}
PART1_SEEDS = [0, 1, 2]
PART1_STEPS = {200: 6000, 500: 4000}
CHI_EVERY, EVERY = 20, 25
NEW_ARMS = {"rbm_dressed": dict(model="rbm_t", rule="local", dressed=True, c_mode="A"),
            "rbm_undressed": dict(model="rbm_t", rule="local", dressed=True, c_mode="zero")}
PART1_ARMS = ["rbm_dressed", "rbm_undressed"]

# Part 2: the split rows
P2_SHAPE = (500, 500)
P2_PRODUCT = 0.01
P2_RATIOS = [1, 2, 4, 8, 16]
P2_WEFF = [0.0, 0.8, 1.0]
P2_SEEDS = [0, 1]
P2_MACHINES = ["circuit", "probit"]
P2_FIT_ITERS = {"F1": 300, "F4a": 500}

# Part 3: the fixed-point scan and the sampled rows
P3_SHAPES = [(100, 100), (500, 500), (250, 1000)]
P3_BETA_V = 0.1
P3_RATIOS = [2 ** k for k in range(0, 17)]           # beta_h = 0.1 / ratio
P3_N = (100, 100)
P3_ROWS = {"probit_hot_para": dict(machine="probit", beta_h=0.1 / 64, g_target=0.8),
           "probit_hot_ord": dict(machine="probit", beta_h=0.1 / 64, g_target=1.25),
           "circuit_below_c100": dict(machine="circuit", beta_h=1.2e-3, c=100.0),
           "circuit_below_c800": dict(machine="circuit", beta_h=1.2e-3, c=800.0),
           "circuit_above_c100": dict(machine="circuit", beta_h=5e-3, c=100.0),
           "circuit_above_c800": dict(machine="circuit", beta_h=5e-3, c=800.0)}
SIGMA0, BETA, G_LEAK = 1e-3, 0.1, 1e-4


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    raise TypeError(str(type(o)))


def jdump(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=_default)


def jload(path):
    with open(path) as f:
        return json.load(f)


def log(msg, name="log.txt"):
    ROOT.mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(ROOT / name, "a") as f:
        f.write(line + "\n")


def claim(name):
    """A claim file under ROOT/claims so two lanes can share one row list; True when this process holds it."""
    d = ROOT / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / f"{name}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, str(os.getpid()).encode()); os.close(fd)
        return True
    except FileExistsError:
        return False


def unclaim(name):
    (ROOT / "claims" / f"{name}.claim").unlink(missing_ok=True)


# ---------------------------------------------------------------------------------------------------------------------
# the thread's drivers, installed under this task's root (never at import)
# ---------------------------------------------------------------------------------------------------------------------
_DRV = {}


def _drivers():
    if not _DRV:
        from experiments import e4_fss_theory as F
        base, B, C, Dz, Q = F._drivers()
        B.ROOT = ROOT; C.ROOT = ROOT; Dz.ROOT = ROOT; C.COORD = COORD; Dz.COORD = COORD
        C.ARMS.update(NEW_ARMS)
        _DRV.update(base=base, B=B, C=C, Dz=Dz, Q=Q, F=F)
    return _DRV["base"], _DRV["B"], _DRV["C"], _DRV["Dz"], _DRV["Q"]


def c_first_order(beta_h, beta_v, g):
    """D-W eq. 13 (experiments/e4_rkm_description.c_first_order, the same formula): c_A = (beta_h - beta_v) / (beta_h (1 + g))."""
    return (beta_h - beta_v) / (beta_h * (1.0 + g))


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the dressed sampler and the training arm
# ---------------------------------------------------------------------------------------------------------------------
class DressedSampler:
    """Block Gibbs of the dressed one-temperature machine on the matched RBM's current (W, a, b):
        p(v, h) proportional to exp( t_v (v^T W_ref h + a_ref . v + b_ref . h) + c |W_ref h|^2 ),
    W_ref = (L1 / 2) sqrt(g_h g_v) W (a_ref, b_ref likewise), t_v = sqrt(beta_v / beta_h) with beta_l = (L1 / 2) g_l (derivation.md section 0), the
    intra-hidden term sampled exactly through an auxiliary Gaussian layer (the description driver's FitSampler: for c > 0, z in R^N_v with
    exp(c |W_ref h|^2) = E_z exp(sqrt(2c) z . W_ref h); for c < 0 through B = sqrtm(mu I - W_ref^T W_ref), z in R^N_h). c is c_A(g) with g = s1(W_ref)^2
    from `refresh` (called at every checkpoint), or 0 for the undressed control; W_ref, a_ref, b_ref follow the model at every sweep."""

    def __init__(self, model, c_mode):
        import torch
        from clln_edges import rkm_noneq as Q
        self.m, self.c_mode = model, c_mode
        gh, gv = float(model.g_h), float(model.g_v)
        self.L1 = Q.L1_PROBIT
        self.scale = 0.5 * self.L1 * math.sqrt(gh * gv)
        self.beta_h, self.beta_v = 0.5 * self.L1 * gh, 0.5 * self.L1 * gv
        self.t_v = math.sqrt(self.beta_v / self.beta_h)
        self.c = 0.0; self.a2 = 0.0; self.g = float("nan"); self.B = None; self.n_refresh = 0
        self.refresh()

    def refresh(self):
        import torch
        W = self.m.W.detach().double(); Wr = self.scale * W
        G = Wr.T @ Wr
        lam, Vec = torch.linalg.eigh(G)
        self.g = float(lam[-1])
        self.c = c_first_order(self.beta_h, self.beta_v, self.g) if self.c_mode == "A" else 0.0
        self.a2 = math.sqrt(2.0 * abs(self.c)) if self.c != 0 else 0.0
        if self.c < 0:
            mu = self.g * (1 + 1e-9)
            self.B = ((Vec * torch.sqrt((mu - lam).clamp_min(0.0))[None, :]) @ Vec.T).to(self.m.W.dtype)
        else:
            self.B = None
        self.n_refresh += 1

    def refs(self):
        m = self.m
        return self.scale * m.W, self.scale * m.a, self.scale * m.b

    def gibbs(self, v, h, k, gen, field_v=None):
        """k sweeps (z | h, h | v z, v | h); h None starts from the undressed hidden conditional of v. Returns (v, h) in the model's dtype.
        field_v (task clln-e4-rkm-dressed-5): an optional (B, N_v) offset added to the visible LOGISTIC field (the symmetric nudge of the two-sided
        rule, (L1 / 2) x the offset in comparator-noise units); None = the landed sampler bit for bit."""
        import torch
        Wr, ar, br = self.refs()
        if h is None:
            f = self.t_v * (v @ Wr + br[None])
            h = 2 * (torch.rand(f.shape, generator=gen, device=f.device, dtype=f.dtype) < torch.sigmoid(2.0 * f)).to(v.dtype) - 1
        for _ in range(k):
            field_h = self.t_v * (v @ Wr + br[None])
            if self.c > 0:
                mean_z = self.a2 * (h @ Wr.T)
                z = mean_z + torch.randn(mean_z.shape, generator=gen, device=mean_z.device, dtype=mean_z.dtype)
                field_h = field_h + self.a2 * (z @ Wr)
            elif self.c < 0:
                mean_z = self.a2 * (h @ self.B)
                z = mean_z + torch.randn(mean_z.shape, generator=gen, device=mean_z.device, dtype=mean_z.dtype)
                field_h = field_h + self.a2 * (z @ self.B)
            h = 2 * (torch.rand(field_h.shape, generator=gen, device=field_h.device, dtype=field_h.dtype) < torch.sigmoid(2.0 * field_h)).to(v.dtype) - 1
            field_v_ = self.t_v * (h @ Wr.T + ar[None])
            if field_v is not None:
                field_v_ = field_v_ + field_v
            v = 2 * (torch.rand(field_v_.shape, generator=gen, device=field_v_.device, dtype=field_v_.dtype) < torch.sigmoid(2.0 * field_v_)).to(v.dtype) - 1
        return v, h


def make_part1_run(shape, arm, seed, steps=None, tag="", chi_every=CHI_EVERY):
    base, B, C, Dz, Q = _drivers()
    import torch
    from clln_edges import rkm
    n_v, n_h = PART1_SHAPES[shape]; ds = f"planted{n_v}"
    S = dict(B.SETTING); S["sizes"] = {ds: [n_h]}
    steps = steps or PART1_STEPS[int(round(math.sqrt(n_v * n_h)))]
    S["chi_schedule"] = [(steps, chi_every)]; S["chi_every"] = 10 ** 9; S["steps"] = S["steps_mnist"] = steps
    S["rbm_sigma0"] = B.rbm_sigma0(n_v, n_h, ds, S)

    class DressedRun(Dz.Run):
        """The matched RBM's row (arm model rbm_t: ProbitRBM, the circuit's init, rate and clip, PCD-1 on 64 chains, the probit data phase at g_h)
        with the free phase and the estimator's chain replaced by the dressed sampler. The data phase, the rule, the rate, the init and the
        chi protocol are the landed rbm_t arm's bit for bit (Dz.Run.update's probit branch, B.Run.chi_and_tau)."""

        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            assert self.is_probit
            self.sampler = DressedSampler(self.model, self.spec["c_mode"])
            s = self.sampler
            self.config.update(dressed=dict(c_mode=s.c_mode, L1=s.L1, scale_W_ref=s.scale, beta_lin_h=s.beta_h, beta_lin_v=s.beta_v, t_v=s.t_v, c_init=s.c, g_init=s.g,
                                            note="documented control arm: the free phase and the chi chains are the dressed one-temperature machine's block Gibbs (derivation.md 1.1); no landed machine is retrained"))
            jdump(self.config, self.dir / "config.json")

        def update(self):
            m = self.model
            xb = self.minibatch(); yd = m.sample_h(xb, self.gen)
            self.x_free, self.y_free = self.sampler.gibbs(self.x_free, self.y_free, self.k, self.gen)
            Bn = xb.shape[0]
            dW = 0.5 * self.rate * (xb.T @ yd / Bn - self.x_free.T @ self.y_free / Bn)
            da = 0.5 * self.rate * (xb.mean(0) - self.x_free.mean(0)); db = 0.5 * self.rate * (yd.mean(0) - self.y_free.mean(0))
            m.apply(dW, da, db)

        def chi_and_tau(self, U, k, V=None):
            S_ = self.setting; Bc = S_["chi_chains"]; n = S_["chi_sweeps"]
            gen = torch.Generator(device=self.device).manual_seed(777 + self.seed)
            idx = self.rng.choice(self.X.shape[0], Bc, replace=True); x = self.X[idx].clone(); y = None
            Uk = torch.tensor(U[:, :k], device=self.device, dtype=self.X.dtype)
            Vk = torch.tensor(V[:, :k], device=self.device, dtype=self.X.dtype) if V is not None else None
            ms = []; mh = []
            for t in range(n):
                x, y = self.sampler.gibbs(x, y, 1, gen)
                ms.append(((x / self.half) @ Uk / self.n_v))
                if Vk is not None:
                    mh.append(((y / self.half) @ Vk / self.nh))
            M = torch.stack(ms).cpu().numpy(); burn = n // 4
            out = self._moments(M, burn, k, self.n_v)
            if Vk is not None:
                out["hidden"] = self._moments(torch.stack(mh).cpu().numpy(), burn, k, self.nh)
            return out

        def checkpoint(self, step):
            self.sampler.refresh()
            row = super().checkpoint(step)
            row.update(dress_c=self.sampler.c, dress_g=self.sampler.g, dress_t_v=self.sampler.t_v)
            return row

    return DressedRun(ds, arm, n_h, seed, "cpu", S, Dz.get_rates(), steps=steps, tag=tag, every=EVERY)


def cmd_run(a):
    import torch
    torch.set_num_threads(1)
    rid = f"planted{PART1_SHAPES[a.shape][0]}_{a.arm}_nh{PART1_SHAPES[a.shape][1]}_s{a.seed}" + (f"_{a.tag}" if a.tag else "")
    d = ROOT / "runs" / rid
    if (d / "log.txt").exists() and "done" in open(d / "log.txt").read() and not a.fresh:
        print("exists", rid); return
    if not claim(rid):
        print("claimed", rid); return
    try:
        r = make_part1_run(a.shape, a.arm, a.seed, steps=a.steps, tag=a.tag)
        r.train()
    finally:
        unclaim(rid)


def cmd_bench(a):
    """The cost per update and per chi checkpoint of the dressed arm against rbm_t at (100, 400) and (250, 1000)."""
    import torch
    torch.set_num_threads(1)
    base, B, C, Dz, Q = _drivers()
    out = {}
    for shape in a.shapes:
        for arm in ("rbm_t", "rbm_dressed"):
            if arm == "rbm_t":
                n_v, n_h = PART1_SHAPES[shape]; ds = f"planted{n_v}"
                S = dict(B.SETTING); S["sizes"] = {ds: [n_h]}; S["chi_schedule"] = [(10 ** 9, 10 ** 9)]
                r = Dz.Run(ds, arm, n_h, 0, "cpu", S, Dz.get_rates(), steps=100, tag="bench", every=10 ** 9)
            else:
                r = make_part1_run(shape, arm, 0, steps=100, tag="bench")
                r.setting["chi_schedule"] = [(10 ** 9, 10 ** 9)]
            r.t0 = time.time(); r.checkpoint(0)
            t = time.time()
            for _ in range(50):
                r.update()
            t_up = (time.time() - t) / 50
            W = r.model.W.detach().cpu().numpy(); U, Sv, Vt = __import__("clln_edges.rkm", fromlist=["svd_np"]).svd_np(W)
            t = time.time(); r.chi_and_tau(U, 6, V=Vt.T); t_chi = time.time() - t
            out[f"{shape}_{arm}"] = dict(s_per_update=t_up, s_per_chi=t_chi, est_row_h=(PART1_STEPS[int(round(math.sqrt(r.n_v * r.nh)))] * (t_up + t_chi / CHI_EVERY)) / 3600)
            print(shape, arm, json.dumps(out[f"{shape}_{arm}"]), flush=True)
    jdump(dict(generated=utcnow(), rows=out), ROOT / "bench.json")


def chi_with(sampler_kind, run, U, V, n_sweeps, burn, seed_offset=0):
    """The Bachtis estimator on a run's current (W, a, b) with either chain: 'dressed' (run.sampler) or 'probit' (the matched RBM's own block Gibbs,
    rkm.ProbitRBM.gibbs), 128 chains from data rows, n_sweeps with the given burn-in; chi, chiabs, tau, mabs on both layers along u1 / v1."""
    import torch
    from clln_edges import rkm
    S_ = run.setting; Bc = S_["chi_chains"]
    gen = torch.Generator(device=run.device).manual_seed(777 + run.seed + seed_offset)
    rng = np.random.default_rng(555 + run.seed + seed_offset)
    idx = rng.choice(run.X.shape[0], Bc, replace=True); x = run.X[idx].clone(); y = None
    Uk = torch.tensor(U[:, :1], device=run.device, dtype=run.X.dtype); Vk = torch.tensor(V[:, :1], device=run.device, dtype=run.X.dtype)
    ms = []; mh = []
    for t in range(n_sweeps):
        if sampler_kind == "dressed":
            x, y = run.sampler.gibbs(x, y, 1, gen)
        else:
            x, y = run.model.gibbs(x, 1, gen)
        ms.append(((x / run.half) @ Uk / run.n_v)); mh.append(((y / run.half) @ Vk / run.nh))
    M = torch.stack(ms).cpu().numpy(); Mh = torch.stack(mh).cpu().numpy()
    out = {}
    for name, A, n in (("v", M, run.n_v), ("h", Mh, run.nh)):
        Mf = A[burn:].reshape(-1); ma = np.abs(Mf).mean(); m2 = (Mf ** 2).mean()
        out[name] = dict(chi=float(n * Mf.var()), chiabs=float(n * (m2 - ma ** 2)), mabs=float(ma * math.sqrt(n)), tau=float(rkm.integrated_autocorr(A[burn:, :, 0])),
                         sign_flip_rate=float((np.sign(A[burn + 1:, :, 0]) != np.sign(A[burn:-1, :, 0])).mean()), n_kept=int(A.shape[0] - burn))
    return out


def cmd_xchi(a):
    """The cross-estimator check: train the dressed arm AND the matched RBM (rbm_t) from the same seed to the given step, and at each one's W read
    the estimator with both chains (the dressed sampler and the probit block Gibbs) at the protocol's 300 sweeps (burn 75) and at 1200 sweeps
    (burn 300): separates the sampler's mixing from the trajectory and from the static description."""
    import torch
    torch.set_num_threads(1)
    base, B, C, Dz, Q = _drivers()
    from clln_edges import rkm
    out = dict(shape=a.shape, seed=a.seed, step=a.step, generated=utcnow(), rows={})
    runs = {}
    for arm in ("rbm_dressed", "rbm_t"):
        if arm == "rbm_dressed":
            r = make_part1_run(a.shape, arm, a.seed, steps=a.step, tag="xchi")
        else:
            n_v, n_h = PART1_SHAPES[a.shape]; ds = f"planted{n_v}"
            S = dict(B.SETTING); S["sizes"] = {ds: [n_h]}; S["chi_schedule"] = [(10 ** 9, 10 ** 9)]; S["chi_every"] = 10 ** 9
            S["rbm_sigma0"] = B.rbm_sigma0(n_v, n_h, ds, S)
            r = Dz.Run(ds, arm, n_h, a.seed, "cpu", S, Dz.get_rates(), steps=a.step, tag="xchi", every=10 ** 9)
        r.setting["chi_schedule"] = [(10 ** 9, 10 ** 9)]; r.setting["chi_every"] = 10 ** 9
        r.t0 = time.time(); r.checkpoint(0)
        for step in range(1, a.step + 1):
            r.update()
            if arm == "rbm_dressed" and step % EVERY == 0:
                r.sampler.refresh()                                   # the rows refresh c at every checkpoint (every 25 updates): the same here
            if step % 1000 == 0:
                print(arm, "step", step, f"{time.time() - r.t0:.0f}s", "sv1", f"{float(np.linalg.svd(r.model.W.detach().cpu().numpy(), compute_uv=False)[0]):.5f}", flush=True)
        runs[arm] = r
    # the dressed sampler on the rbm_t trajectory's W needs a sampler built on that model
    runs["rbm_t"].sampler = DressedSampler(runs["rbm_t"].model, "A")
    runs["rbm_dressed"].sampler.refresh()
    for arm, r in runs.items():
        W = r.model.W.detach().cpu().numpy(); U, Sv, Vt = rkm.svd_np(W)
        out["rows"][arm] = dict(sv1=float(Sv[0]), g=r.sampler.g, c=r.sampler.c, align_u1=float(np.abs(U[:, 0] @ r.modes[:, 0])))
        for kind in ("dressed", "probit"):
            for (n_sw, burn) in ((300, 75), (1200, 300)):
                t0 = time.time(); res = chi_with(kind, r, U, Vt.T, n_sw, burn)
                out["rows"][arm][f"{kind}_{n_sw}"] = dict(res, seconds=time.time() - t0)
                print(arm, kind, n_sw, json.dumps({k: round(v, 3) for k, v in res["v"].items()}), "h chi", round(res["h"]["chi"], 2), flush=True)
    # the overlap of the two trajectories' W (cosine of the whole matrices and of their top directions)
    Wd = runs["rbm_dressed"].model.W.detach().cpu().numpy(); Wt = runs["rbm_t"].model.W.detach().cpu().numpy()
    out["trajectory"] = dict(cos_W=float((Wd * Wt).sum() / (np.linalg.norm(Wd) * np.linalg.norm(Wt))), rel_diff_W=float(np.linalg.norm(Wd - Wt) / np.linalg.norm(Wt)),
                             cos_u1=float(abs(rkm.svd_np(Wd)[0][:, 0] @ rkm.svd_np(Wt)[0][:, 0])), sv1=[float(rkm.svd_np(Wd)[1][0]), float(rkm.svd_np(Wt)[1][0])])
    d = ROOT / "xchi"; d.mkdir(parents=True, exist_ok=True)
    jdump(out, d / f"{a.shape}_s{a.seed}_step{a.step}.json"); print(json.dumps(out["trajectory"]))


# ---------------------------------------------------------------------------------------------------------------------
# Part 2: the split rows on the description driver's protocol
# ---------------------------------------------------------------------------------------------------------------------
def split_betas(ratio):
    """(beta_h, beta_v) at the product P2_PRODUCT with beta_h / beta_v = ratio (the hidden layer the colder one)."""
    bv = math.sqrt(P2_PRODUCT / ratio); return bv * ratio, bv


def split_chains(W, n_v, n_h, beta_h, beta_v):
    """The split-beta machines on one coupling matrix W (siemens): the circuit (per-node conductance normalisation, the leak) with beta_h on the
    hidden comparators and beta_v on the visible ones, and the matched probit (frozen c_h, c_v) with g_h = sqrt(beta_h N_v) / c_h, g_v = sqrt(beta_v N_h) / c_v."""
    import torch
    from clln_edges import rkm_noneq as Q

    class SplitCircuitChain(Q.CircuitChain):
        """CircuitChain with per-layer betas; `beta` is kept at the geometric mean so that effective_coupling_circuit (which depends on the product
        only) stays the two-beta formula."""

        def __init__(self, W, a, b, beta_h, beta_v, g_leak):
            super().__init__(W, a, b, beta=math.sqrt(beta_h * beta_v), g_leak=g_leak); self.beta_h, self.beta_v = float(beta_h), float(beta_v)

        def gain_h(self):
            return math.sqrt(self.beta_h * self.n_v) / self.M_h()

        def gain_v(self):
            return math.sqrt(self.beta_v * self.n_h) / self.M_v()

    c_h = n_v * SIGMA0 * math.sqrt(2 / math.pi); c_v = n_h * SIGMA0 * math.sqrt(2 / math.pi)
    a = torch.zeros(n_v, dtype=torch.float64); b = torch.zeros(n_h, dtype=torch.float64)
    return {"circuit": SplitCircuitChain(W, a, b, beta_h, beta_v, G_LEAK),
            "probit": Q.ProbitChain(W, a, b, g_h=math.sqrt(beta_h * n_v) / c_h, g_v=math.sqrt(beta_v * n_h) / c_v)}


def p2_row_id(machine, ratio, w, seed):
    return f"p2_{machine}_r{ratio}_w{w:g}_s{seed}"


def p2_parse(rid):
    _, machine, r, w, s = rid.split("_")
    return machine, int(r[1:]), float(w[1:]), int(s[1:])


def p2_rows():
    out = []
    for seed in P2_SEEDS:
        for ratio in P2_RATIOS:
            if ratio == 1 and seed != 0:
                continue
            for w in P2_WEFF:
                for m in P2_MACHINES:
                    out.append(p2_row_id(m, ratio, w, seed))
    return out


def p2_instance(machine, ratio, w, seed):
    from experiments import e4_rkm_description as D
    n_v, n_h = P2_SHAPE
    bh, bv = split_betas(ratio)
    c, W, w_shared = D.set_shared_weff(n_v, n_h, w, seed)
    ch = split_chains(W, n_v, n_h, bh, bv)[machine]
    U, S, Vt = np.linalg.svd(W.numpy(), full_matrices=False)
    return dict(c=c, W=W, weff_shared=w_shared, ch=ch, U=U, S=S, V=Vt.T, beta_h=bh, beta_v=bv)


def p2_predictions(inst):
    """The declared numbers of a Part 2 row: c_A, c_B, their ratio (derivation.md eq. 2.4 with the row's own bulk factors), t_v, g."""
    from experiments import e4_rkm_description as D
    ch = inst["ch"]; Wr, ref = D.ref_coupling(ch)
    p = D.dressing_predictions(ch, inst["U"][:, 0], inst["V"][:, 0], inst["S"], ref)
    p["ratio_B_over_A"] = p["c_B"] / p["c_A"] if ("c_B" in p and p["c_A"] != 0) else float("nan")
    p["beta_lin_h"], p["beta_lin_v"] = ref["beta_lin_h"], ref["beta_lin_v"]
    return p, ref, Wr


def cmd_part2(a):
    import torch
    torch.set_num_threads(1)
    from experiments import e4_rkm_description as D
    out_dir = ROOT / "part2"; out_dir.mkdir(parents=True, exist_ok=True)
    for rid in a.row:
        path = out_dir / f"{rid}.json"
        if path.exists() and not a.fresh:
            print("exists", rid); continue
        if not claim(rid):
            print("claimed", rid); continue
        try:
            t0 = time.time()
            machine, ratio, w, seed = p2_parse(rid)
            inst = p2_instance(machine, ratio, w, seed); ch = inst["ch"]; n_v, n_h = P2_SHAPE
            pred, ref, Wr_np = p2_predictions(inst); Wr = torch.tensor(Wr_np, dtype=torch.float64)
            rec = dict(id=rid, machine=machine, ratio=ratio, beta_h=inst["beta_h"], beta_v=inst["beta_v"], n_v=n_v, n_h=n_h, w_target=w, seed=seed, c_planted=inst["c"],
                       weff_shared=inst["weff_shared"], sv=inst["S"][:4].tolist(), ref=ref, prediction=pred, generated=utcnow(),
                       protocol="the description driver's Part 1: pi_B from 128 chains x 900 sweeps after 300 of burn-in, chains 0..63 train the fits, 64..127 held out; F1 and F4a by moment matching")
            V, H = D.sample_machine(ch, D.CHAINS, D.SWEEPS, D.BURN, seed)
            rec["sampling_seconds"] = time.time() - t0
            Vtr, Htr = V[::D.THIN, :D.CHAINS // 2].double().reshape(-1, n_v), H[::D.THIN, :D.CHAINS // 2].double().reshape(-1, n_h)
            summ = D.data_summary(Wr, Vtr, Htr); del Vtr, Htr
            md_test = D.moment_set(V[:, D.CHAINS // 2:], H[:, D.CHAINS // 2:], Wr, inst["U"], inst["V"])
            md_train = D.moment_set(V[:, :D.CHAINS // 2], H[:, :D.CHAINS // 2], Wr, inst["U"], inst["V"])
            rec["data_test"] = {k: v for k, v in md_test.items() if not k.startswith("node")}
            fits = {}; t1 = time.time()
            f1, Vm, Hm, th1 = D.fit_family("F1", Wr, summ, None, P2_FIT_ITERS["F1"], seed)
            mm = D.moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f1["held_out"] = D.compare_moments(md_test, mm); f1["train"] = D.compare_moments(md_train, mm)
            f1["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F1"] = f1
            f4a, Vm, Hm, th4a = D.fit_family("F4a", Wr, summ, dict(log_beta=float(th1["log_beta"]), c=pred.get("c_A", 0.0)), P2_FIT_ITERS["F4a"], seed)
            mm = D.moment_set(Vm, Hm, Wr, inst["U"], inst["V"]); f4a["held_out"] = D.compare_moments(md_test, mm); f4a["train"] = D.compare_moments(md_train, mm)
            f4a["model_moments"] = {k: v for k, v in mm.items() if not k.startswith("node")}; fits["F4a"] = f4a
            rec["fits"] = fits; rec["fit_seconds"] = time.time() - t1
            S = np.array(md_test["cov_modes"]); k = S.shape[0] // 2
            rc = D.reduced_chain(ch, inst["U"][:, 0], inst["V"][:, 0], inst["S"])
            rec["quasipotential"] = {kk: vv for kk, vv in rc.items() if not kk.startswith("grid") and not kk.startswith("p_")}
            rec["quasipotential"]["sampled"] = dict(chi_v=float(S[0, 0]), chi_h=float(S[k, k]), corr_B=float(S[0, k] / math.sqrt(S[0, 0] * S[k, k])), mabs_v=md_test["absqv"][0], mabs_h=md_test["absqh"][0])
            rec["seconds"] = time.time() - t0
            jdump(rec, path)
            log(f"part2 {rid}: g {pred['g']:.3f} | F1 beta' {f1['beta_prime']:.3f} z {f1['held_out']['all_mean_abs_z']:.2f} | F4a c {f4a['c']:.3f} (A {pred['c_A']:.3f}, B {pred.get('c_B', float('nan')):.3f}, B/A {pred['ratio_B_over_A']:.2f}) "
                f"beta' {f4a['beta_prime']:.3f} (t_v {ref['t_v']:.3f}) z {f4a['held_out']['all_mean_abs_z']:.2f} | chi_v {S[0, 0]:.2f} chi_h {S[k, k]:.2f} | {rec['seconds']:.0f}s")
        finally:
            unclaim(rid)


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: the hot-layer onset in the fixed-point equations, and the sampled rows
# ---------------------------------------------------------------------------------------------------------------------
def layers_rbm_2t(n_v, n_h, lam, beta_h, beta_v):
    """The two-temperature LOGISTIC machine's layer maps (the theory driver's `rbm` ignores the betas: it is the one-temperature RBM): m_h = E_z tanh(beta_h
    (lam N_v m_v + D z)), bare gain beta_h lam N_v, bulk variance beta_h^2 N_v sigma_rbm^2 with the Bachtis init sigma_rbm = 0.632 / (sqrt N_v + sqrt N_h)."""
    from experiments import e4_rkm_theory as T
    s = T.BULK_WEFF_INIT / (math.sqrt(n_v) + math.sqrt(n_h))
    return T.logistic_layer(beta_h * lam * n_v, beta_h ** 2 * n_v * s * s), T.logistic_layer(beta_v * lam * n_h, beta_v ** 2 * n_h * s * s)


def layers_of(machine, n_v, n_h, lam, beta_h, beta_v):
    from experiments import e4_rkm_theory as T
    if machine == "rbm":
        return layers_rbm_2t(n_v, n_h, lam, beta_h, beta_v)
    return T.layers_for(machine, n_v, n_h, lam, beta_h, beta_v)


def lam_at_gain(machine, n_v, n_h, g_target, beta_h, beta_v, lo=1e-12, hi=1.0):
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        Lh, Lv = layers_of(machine, n_v, n_h, mid, beta_h, beta_v)
        if Lh["K"] * Lv["K"] < g_target:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def onset_scan(machine, n_v, n_h, beta_v=P3_BETA_V, ratios=P3_RATIOS):
    """lambda_c(beta_h) at g = 1 (the renormalised round trip) by bisection on the layer maps, the bare onset w_eff^2 there, the circuit's g_max (the
    gain at the unanimous vote, derivation.md eq. 3.3) and whether the onset exists at all. Closed forms (derivation.md 3.1, corrected 2026-10-28
    17:05Z): probit lambda_c = sigma0 [(1 + pi beta_h/2)(1 + pi beta_v/2)]^(1/4) / (beta_h beta_v N_v N_h)^(1/4) (the comparator gains are sqrt(beta N),
    so lambda_c follows beta_h^(-1/4)); logistic lambda_c = 1 / sqrt(beta_h beta_v N_v N_h (1 - q_h)(1 - q_v)) (beta_h^(-1/2), the brief's product form)."""
    rows = []
    for r in ratios:
        bh = beta_v / r
        Lh1, Lv1 = layers_of(machine, n_v, n_h, 1e4 if machine == "rbm" else 1.0, bh, beta_v)
        g_at_1 = Lh1["K"] * Lv1["K"]                              # lambda = 1 S (1e4 for the unbounded logistic W): far past the clip, the circuit at its ceiling
        rec = dict(machine=machine, n_v=n_v, n_h=n_h, beta_h=bh, beta_v=beta_v, ratio=r, g_at_lambda_1=g_at_1,
                   g_max_formula=(2 / math.pi) * math.sqrt(bh * beta_v * n_v * n_h) if machine == "circuit" else float("inf"),
                   sigma_h=1 / math.sqrt(bh * n_v), sigma_v=1 / math.sqrt(beta_v * n_h))
        if g_at_1 >= 1.0:
            lam = lam_at_gain(machine, n_v, n_h, 1.0, bh, beta_v, hi=(1e4 if machine == "rbm" else 1.0))
            Lh, Lv = layers_of(machine, n_v, n_h, lam, bh, beta_v)
            if machine == "probit":
                lam_formula = SIGMA0 * ((1 + math.pi * bh / 2) * (1 + math.pi * beta_v / 2)) ** 0.25 / (bh * beta_v * n_v * n_h) ** 0.25
            elif machine == "rbm":
                lam_formula = 1.0 / math.sqrt(bh * beta_v * n_v * n_h * (1 - Lh["q"]) * (1 - Lv["q"]))
            else:
                lam_formula = float("nan")
            rec.update(onset=True, lambda_c=lam, weff2_bare_onset=Lh["K0"] * Lv["K0"], D_h2=Lh["D2"], D_v2=Lv["D2"], K_h=Lh["K"], K_v=Lv["K"], q_h=Lh["q"], q_v=Lv["q"],
                       lambda_c_formula=lam_formula, c_planted_at_onset=lam * math.sqrt(n_v * n_h) / SIGMA0)
        else:
            rec.update(onset=False)
        rows.append(rec)
    out = dict(machine=machine, n_v=n_v, n_h=n_h, beta_v=beta_v, rows=rows)
    if machine == "circuit":
        out["beta_h_star_formula"] = (math.pi / 2) ** 2 / (beta_v * n_v * n_h)
        lost = [r for r in rows if not r["onset"]]; kept = [r for r in rows if r["onset"]]
        out["beta_h_star_bracket"] = [max(r["beta_h"] for r in lost) if lost else 0.0, min(r["beta_h"] for r in kept) if kept else float("nan")]
    return out


def p3_matrix(n_v, n_h, c, seed):
    from clln_edges import rkm_noneq as Q
    W, u0, v0 = Q.planted_W(n_v, n_h, c, seed, SIGMA0)
    U, S, Vt = np.linalg.svd(W.numpy(), full_matrices=False)
    return W, U, S, Vt.T


def p3_probit_at_gain(n_v, n_h, beta_h, beta_v, g_target, seed):
    """The planted amplitude c such that the matched probit's renormalised round trip along u1 is g_target: the bare w_eff^2 target is
    g_target sqrt((1 + D_h^2)(1 + D_v^2)) with the ensemble D^2 = pi beta / 2 (derivation.md 3.1), bisection on c of planted_W."""
    from clln_edges import rkm_noneq as Q
    Dh2, Dv2 = math.pi * beta_h / 2, math.pi * beta_v / 2
    target = math.sqrt(g_target * math.sqrt((1 + Dh2) * (1 + Dv2)))
    def w_of(c):
        W, U, S, V = p3_matrix(n_v, n_h, c, seed)
        ch = split_chains(W, n_v, n_h, beta_h, beta_v)["probit"]
        return Q.effective_coupling_probit(ch, U[:, 0]), (W, U, S, V, ch)
    lo, hi = 0.0, 2000.0
    for _ in range(60):
        mid = 0.5 * (lo + hi); w, pack = w_of(mid)
        if w < target:
            lo = mid
        else:
            hi = mid
    c = 0.5 * (lo + hi); w, pack = w_of(c)
    return c, w, target, pack


def p3_sample(ch, U, V, S, seed, chains=128, sweeps=900, burn=300):
    """The description driver's chains on a split machine: the visible and hidden amplitudes along u1 / v1, their moments, the Binder ratio and
    the reduced chain's finite-N prediction."""
    import torch
    from experiments import e4_rkm_description as D
    n_v, n_h = ch.W.shape
    Vs, Hs = D.sample_machine(ch, chains, sweeps, burn, seed)
    u1 = torch.tensor(U[:, 0]); v1 = torch.tensor(V[:, 0])
    qv = (Vs.double().reshape(-1, n_v) @ u1).numpy(); qh = (Hs.double().reshape(-1, n_h) @ v1).numpy()
    def mom(q, n):
        m2 = float((q ** 2).mean()); m4 = float((q ** 4).mean()); ma = float(np.abs(q).mean())
        return dict(chi=float(q.var()), chiabs=m2 - ma ** 2, mabs=ma, m2=m2, binder=m4 / max(m2 ** 2, 1e-30), mabs_per_spin=ma / math.sqrt(n), frac_sign_flips=float((np.sign(q[1:]) != np.sign(q[:-1])).mean()))
    out = dict(v=mom(qv, n_v), h=mom(qh, n_h), corr_vh=float(np.corrcoef(qv, qh)[0, 1]))
    rc = D.reduced_chain(ch, U[:, 0], V[:, 0], S)
    out["reduced_chain"] = {k: v for k, v in rc.items() if not k.startswith("grid") and not k.startswith("p_")}
    hv, ev = np.histogram(qv, bins=50, density=True)
    out["hist_qv"] = dict(edges=ev.tolist(), density=hv.tolist())
    return out


def p3_row_setup(name, spec, seed=0):
    """The matrix and the chain of a sampled Part 3 row (no sampling), with the mean-field numbers."""
    from clln_edges import rkm_noneq as Q
    from experiments import e4_rkm_theory as T
    n_v, n_h = P3_N; bv = P3_BETA_V; bh = spec["beta_h"]
    if spec["machine"] == "probit":
        c, w, target, (W, U, S, V, ch) = p3_probit_at_gain(n_v, n_h, bh, bv, spec["g_target"], seed)
        lam = c * SIGMA0 / math.sqrt(n_v * n_h)
        Lh, Lv = T.layers_for("probit", n_v, n_h, lam, bh, bv)
        info = dict(c_planted=c, weff_bare=w, weff_bare_target=target, g_target=spec["g_target"], lam=lam, g_ensemble=Lh["K"] * Lv["K"], D_h2=Lh["D2"], D_v2=Lv["D2"])
    else:
        c = spec["c"]; W, U, S, V = p3_matrix(n_v, n_h, c, seed)
        ch = split_chains(W, n_v, n_h, bh, bv)["circuit"]
        lam = c * SIGMA0 / math.sqrt(n_v * n_h)
        Lh, Lv = T.layers_for("circuit", n_v, n_h, lam, bh, bv)
        info = dict(c_planted=c, lam=lam, weff_bare=Q.effective_coupling_circuit(ch, U[:, 0]), g_ensemble=Lh["K"] * Lv["K"], g_max_formula=(2 / math.pi) * math.sqrt(bh * bv * n_v * n_h),
                    D_h2=Lh["D2"], D_v2=Lv["D2"], K_h0=Lh["K0"], K_v0=Lv["K0"], w_absmax=float(W.abs().max()), M_h_mean=float(ch.M_h().mean()), planted_share_of_M=float(lam * n_v / ch.M_h().mean()))
    mv, mh, g = T.ordered_fixed_point(Lh, Lv)
    info.update(mean_field=dict(m_v=mv, m_h=mh, g=g, sigma_h=1 / math.sqrt(bh * n_v), sigma_v=1 / math.sqrt(bv * n_h)))
    return dict(name=name, machine=spec["machine"], n_v=n_v, n_h=n_h, beta_h=bh, beta_v=bv, seed=seed, **info), (W, U, S, V, ch)


def cmd_part3(a):
    import torch
    torch.set_num_threads(1)
    from experiments import e4_rkm_description as D
    out_dir = ROOT / "part3"; out_dir.mkdir(parents=True, exist_ok=True)
    theory = {f"{m}_{nv}x{nh}": onset_scan(m, nv, nh) for m in ("probit", "circuit", "rbm") for (nv, nh) in P3_SHAPES}
    jdump(dict(generated=utcnow(), scans=theory), out_dir / "theory.json")
    for key, sc in theory.items():
        print(key, "beta_h_star", sc.get("beta_h_star_formula"), sc.get("beta_h_star_bracket"), "onsets", sum(r["onset"] for r in sc["rows"]), "of", len(sc["rows"]), flush=True)
    if a.theory_only:
        return
    for name, spec in P3_ROWS.items():
        if a.rows and name not in a.rows:
            continue
        path = out_dir / f"{name}.json"
        if path.exists() and not a.fresh:
            print("exists", name); continue
        if not claim(name):
            continue
        try:
            t0 = time.time()
            rec, (W, U, S, V, ch) = p3_row_setup(name, spec)
            u1, v1 = U[:, 0], V[:, 0]
            rec["sampled"] = p3_sample(ch, U, V, S, spec.get("seed", 0))
            rec["seconds"] = time.time() - t0
            jdump(rec, path)
            s = rec["sampled"]
            log(f"part3 {name}: g_ens {rec['g_ensemble']:.3f} mf m_v {rec['mean_field']['m_v']:.3f} | sampled mabs_v/spin {s['v']['mabs_per_spin']:.3f} chi_v {s['v']['chi']:.2f} binder {s['v']['binder']:.2f} | rc mabs {s['reduced_chain']['mabs_v'] / math.sqrt(rec['n_v']):.3f} q* {s['reduced_chain']['q_star'] / math.sqrt(rec['n_v']):.3f} | {rec['seconds']:.0f}s")
        finally:
            unclaim(name)


# ---------------------------------------------------------------------------------------------------------------------
# declaration, queue, coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def landed_reference():
    """The landed rows' first-transition peaks at the four shapes (results/e4_fss_theory/landed_peaks.json, root noneq, arms paper, rbm_t, rbm_pcd):
    geometric means over realizations of chi_v, chi_h, chiabs, the ratio, the slaving, the step at the peak and the m_abs ratio."""
    L = jload(FSS_ROOT / "landed_peaks.json")["rows"]
    out = {}
    for shape, (n_v, n_h) in PART1_SHAPES.items():
        for arm in ("paper", "rbm_t", "rbm_pcd"):
            rs = [r for r in L if r["n_v"] == n_v and r["n_h"] == n_h and r["arm"] == arm and r.get("root") == "noneq" and r.get("peak_first") and not r.get("sigma_q") and not r.get("freeze_bias")]
            if not rs:
                continue
            gm = lambda vals: float(np.exp(np.mean(np.log([v for v in vals if v and np.isfinite(v) and v > 0]))))
            out[f"{shape}_{arm}"] = dict(shape=shape, n_v=n_v, n_h=n_h, arm=arm, n=len(rs), ids=[r["id"] for r in rs],
                                        chi_v_peak=gm([r["peak_first"]["chi_peak"] for r in rs]), chi_h_peak=gm([r["peak_first"].get("chih_peak") for r in rs]),
                                        chiabs_v_peak=gm([r.get("chiabs_v_peak") for r in rs]), chiabs_h_peak=gm([r.get("chiabs_h_peak") for r in rs]),
                                        ratio_chi=gm([r["peak_first"].get("chih_peak") / r["peak_first"]["chi_peak"] for r in rs]),
                                        m_ratio=gm([r["state_at_v_peak"]["m_abs_h"] / r["state_at_v_peak"]["m_abs_v"] for r in rs]),
                                        step_at_peak=float(np.mean([r["peak_first"]["step_at_peak"] for r in rs])),
                                        step_dep_mode1=float(np.mean([r["departures"].get("1") or np.nan for r in rs])) if any(r["departures"].get("1") for r in rs) else float("nan"),
                                        w_at_peak=float(np.mean([r["peak_first"]["w_at_peak"] for r in rs])))
    return out


def cmd_declare(a):
    import torch
    torch.set_num_threads(1)
    path = ROOT / "declared.json"
    if path.exists() and not a.force:
        print("declared.json exists; use amend"); return
    from experiments import e4_fss_theory as F
    ref = landed_reference()
    # Part 1 per-shape numbers
    p1 = {}
    for shape, (n_v, n_h) in PART1_SHAPES.items():
        law = F.per_layer_law("probit", n_v, n_h)
        t = ref.get(f"{shape}_rbm_t", {}); u = ref.get(f"{shape}_rbm_pcd", {})
        # the undressed control: the one-temperature logistic machine at t_v on W_ref; its bulk D^2 per layer is t_v^2 x the matched machine's
        # (pi beta / 2 on both layers at the init), r = 1 - E tanh^2(D z)
        t_v = (n_v / n_h) ** 0.25
        D2 = t_v ** 2 * math.pi * BETA / 2
        q = F.gauss_mean(lambda x: np.tanh(x) ** 2, math.sqrt(D2))
        p1[shape] = dict(n_v=n_v, n_h=n_h, t_v=t_v, c_A_init=(1 - t_v ** 2) / (1 + 0.45), c_A_onset=(1 - t_v ** 2) / 2,
                         pred_ratio_chi_two_temperature=math.sqrt(n_h / n_v), pred_ratio_chi_one_temperature_control=1.0, note_control="r_h / r_v of the control's own bulk is 1 by symmetry of its bulk variances (D^2 equal on both layers); the landed rbm_pcd ratio is its own bulk's r_h / r_v",
                         pred_m_ratio_two_temperature=(n_v / n_h) ** 0.25, pred_m_ratio_one_temperature=math.sqrt(law["x"]), landed_rbm_t=t, landed_rbm_pcd=u, landed_paper=ref.get(f"{shape}_paper", {}),
                         pred_own_size_equality="chiabs_v / sqrt(N_v) = chiabs_h / sqrt(N_h) within 20 percent (the rbm_t rows: 0.40 / 0.43, 0.23 / 0.21, 0.23 / 0.24, 0.25 / 0.23)")
    # Part 2 per-row numbers
    p2 = {}
    for rid in p2_rows():
        machine, ratio, w, seed = p2_parse(rid)
        inst = p2_instance(machine, ratio, w, seed); pred, ref2, _ = p2_predictions(inst)
        p2[rid] = dict(machine=machine, ratio=ratio, w=w, seed=seed, beta_h=inst["beta_h"], beta_v=inst["beta_v"], weff_shared=inst["weff_shared"], **{k: v for k, v in pred.items()})
        print("part2 predicted", rid, f"g {pred['g']:.3f} c_A {pred['c_A']:.3f} c_B {pred.get('c_B', float('nan')):.3f} B/A {pred['ratio_B_over_A']:.2f} t_v {pred['t_v']:.3f}", flush=True)
    # Part 3 numbers: the scans and the four rows' mean-field and reduced-chain predictions
    scans = {f"{m}_{nv}x{nh}": onset_scan(m, nv, nh) for m in ("probit", "circuit", "rbm") for (nv, nh) in P3_SHAPES}
    p3rows = {}
    from experiments import e4_rkm_description as D
    for name, spec in P3_ROWS.items():
        rec, (W, U, S, V, ch) = p3_row_setup(name, spec)
        rc = D.reduced_chain(ch, U[:, 0], V[:, 0], S)
        rec["reduced_chain_pred"] = dict(mabs_v_per_spin=rc["mabs_v"] / math.sqrt(rec["n_v"]), chi_v=rc["chi_v"], chi_h=rc["chi_h"], q_star_per_spin=rc["q_star"] / math.sqrt(rec["n_v"]), g_lin=rc["lin"]["g"])
        p3rows[name] = rec
        print("part3 predicted", name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec["reduced_chain_pred"].items()}), "mf", json.dumps({k: round(v, 4) for k, v in rec["mean_field"].items()}), flush=True)
    dec = dict(declared_at=utcnow(), task="clln-e4-rkm-dressed-dynamics", base="main ca253388", derivation="results/e4_rkm_dressed_dynamics/derivation.md (written before this declaration)",
               part1=dict(
                   design="arm rbm_dressed: the matched RBM's row (ProbitRBM, the circuit's init N(0, 1e-3), rate 1.275e-6, clip 8e-3, minibatch 64, PCD-1, the probit data phase at g_h, the Bachtis estimator 128 chains x 300 sweeps from data rows, chi every 20 updates, budgets 6000 (N 200) and 4000 (N 500) as the landed noneq rbm_t rows) with the FREE phase and the estimator's chain replaced by the dressed one-temperature machine's block Gibbs: p(v, h) ~ exp(t_v (v W_ref h + a_ref v + b_ref h) + c |W_ref h|^2), W_ref = (L1/2) sqrt(g_h g_v) W, t_v = (N_v / N_h)^(1/4), c = c_A = (beta_h - beta_v) / (beta_h (1 + g)) with g = s1(W_ref)^2 recomputed at every checkpoint (every 25 updates and every chi checkpoint); the control rbm_undressed is the same at c = 0. Shapes (100, 400), (400, 100), (250, 1000), (1000, 250), seeds 0, 1, 2 (the landed rows' seeds: same init, same data stream). Nothing landed is re-run; both arms are documented controls (derivation.md 1.1)",
                   estimator="e4_fss_theory.peaks_of_run on each row (B.curves_of / B.peak_first inside the first transition's window, the state at the visible peak, the departures); geometric means over the three seeds; the landed comparison rows from results/e4_fss_theory/landed_peaks.json (root noneq)",
                   predictions=[
                       "P1a (own-size ratio): chi_h / chi_v at the visible peak of the dressed arm equals sqrt(N_h / N_v) (2.0, 0.5, 2.0, 0.5) within 20 percent on every shape; the undressed control reads within 20 percent of 1.0 (its one-temperature bulk is symmetric)",
                       "P1b (peak heights): chi_v,peak and chi_h,peak of the dressed arm within 20 percent of the landed rbm_t geometric means at the same shape (per_shape.landed_rbm_t); chiabs_v and chiabs_h likewise",
                       "P1c (split): m_abs_h / m_abs_v at the visible peak within 20 percent of (N_v / N_h)^(1/4) (0.707, 1.414, 0.707, 1.414) on the dressed arm",
                       "P1d (own-size equality): chiabs_v / sqrt(N_v) and chiabs_h / sqrt(N_h) equal within 20 percent on the dressed arm; on the control they differ by more than 20 percent on the ratio-4 shapes",
                       "P1e (timing): the step of the first visible peak of the dressed arm within 30 percent of rbm_t's landed mean (4308, 2236, 1607, 1353) and the second data mode's departure step within 30 percent",
                       "P1f (control's law): the control's chi peaks' geometric mean sqrt(chi_v chi_h) equal on the swapped shapes of each pair within 20 percent (the harmonic-mean law); the dressed arm's own-size peaks differ between the swapped shapes by the factor sqrt(N_h / N_v) per layer",
                       "P1g (the dressing along training): c of the dressed arm runs from c_A(g_init) (per_shape.c_A_init at g 0.45) to c_A(1) = (1 - t_v^2) / 2 at the onset, the sign that of N_h - N_v"],
                   alternative="the dressed arm following the control's laws (ratio near 1, harmonic-mean peaks) means the dressing carries the statics but not the dynamics; the dressed arm reproducing the ratio but not the heights or the timing means the stationary state is carried and the walk's speed is not (the bulk moments)",
                   per_shape=p1),
               part2=dict(
                   design="the split-beta circuit (per-node normalisation, leak 1e-4) and the matched probit (frozen c) at (500, 500), beta_h beta_v = 0.01, beta_h / beta_v = 1 (seed 0 only), 2, 4, 8, 16, the coupling matrix set by the description driver's set_shared_weff at bare circuit w_eff 0, 0.8, 1.0 (the same matrix for every split: the bare round trip depends on the product only), seeds 0 and 1; the description driver's protocol (128 x 900 sweeps after 300 burn-in, F1 and F4a by moment matching on chains 0..63, held out 64..127)",
                   predictions=[
                       "P2a: F4a's beta' within 5 percent of t_v = sqrt(beta_v / beta_h) = 1 / sqrt(ratio) at every ratio and w (pi_B keeps the visible conditional exactly)",
                       "P2b: the fitted c follows the Gaussian-level c_B within 30 percent on every row (per_row.c_B); c_A holds within 30 percent only where per_row.ratio_B_over_A <= 1.3 (derivation.md eq. 2.4: ratio 2 everywhere, ratio 4 at w 1.0 and nowhere at ratio 8 and 16 at the init); the ratio fit / c_A rises monotonically with beta_h / beta_v at fixed w and falls with w at fixed ratio",
                       "P2c: the sign of c is positive on every split row and |c| under 0.05 on the ratio-1 rows",
                       "P2d: the held-out mean |z| of F4a rises with the ratio at fixed w (the non-quadratic part of psi_B grows with the temperature difference); F4a stays better than F1 on every row"],
                   per_row=p2),
               part3=dict(
                   theory="derivation.md section 3: the onset g = K_h K_v = 1 is met by raising the coupling for every beta_h > 0 on the probit (frozen normalisation) and the logistic RBM (lambda_c = sigma0 sqrt((1 + pi beta_h/2)(1 + pi beta_v/2)) / sqrt(beta_h beta_v N_v N_h), the bare onset w_eff^2 tending to 1 from above): no T_c^*; the circuit's scale-free comparator bounds the gain at the unanimous vote, g_max = (2/pi) sqrt(beta_h beta_v N_v N_h), so it has beta_h^* = (pi/2)^2 / (beta_v N_v N_h) (2.47e-3 at (100, 100), 9.9e-5 at (500, 500), 4.9e-5 at (250, 1000) at beta_v 0.1), the comparator's resolution limit, which moves to zero as the other layer cools (the product condition still governs): not Martynec's absolute T_c^*",
                   scans=scans,
                   predictions=[
                       "P3a: in the fixed-point scan the probit and the logistic machines have an onset (lambda_c finite) at every ratio down to 2^16 and lambda_c follows beta_h^(-1/2) (the formula within 1e-6 for the probit); the circuit loses its onset between the bracket per_scan.beta_h_star_bracket, which contains beta_h_star_formula",
                       "P3b (probit rows at (100, 100), beta_h 0.1/64, beta_v 0.1): the row at renormalised g 1.25 is ordered (Binder ratio of q_v under 2.0, m_abs_v per spin within 25 percent of the reduced chain's) and the row at g 0.8 paramagnetic (Binder above 2.5, m_abs_v per spin under 0.5 of the ordered row's)",
                       "P3c (circuit rows at (100, 100), beta_v 0.1): at beta_h 1.2e-3 (g_max 0.70) both couplings c 100 and 800 (the clip) are paramagnetic (Binder above 2.5, chi_v under 3); at beta_h 5e-3 (g_max 1.42) c 800 is ordered (Binder under 2.0, m_abs_v per spin within 25 percent of the reduced chain's) and c 100 as the reduced chain predicts (per_row)"],
                   per_row=p3rows),
               compute="CPU only, cores 28 and 29, one single-thread process per lane, CUDA hidden; lane A takes the Part 1 rows first, lane B the Part 2 rows then Part 3, with claims so each helps the other at the end; cut order: the third seed of Part 1, then the (1000, 250) shape",
               amendments=[])
    jdump(dec, path)
    print("declared", path)


def cmd_amend(a):
    dec = jload(ROOT / "declared.json")
    dec.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note))
    jdump(dec, ROOT / "declared.json"); print("amended", len(dec["amendments"]))


def part1_rows():
    out = []
    for seed in PART1_SEEDS:
        for shape in PART1_SHAPES:
            for arm in PART1_ARMS:
                out.append(f"run --shape {shape} --arm {arm} --seed {seed}")
    return out


def cmd_queue(a):
    p1 = part1_rows(); p2 = [f"part2 --row {r}" for r in p2_rows()]; p3 = ["part3"]
    (ROOT / "lane_a.txt").write_text("\n".join(p1 + p2 + p3) + "\n")
    (ROOT / "lane_b.txt").write_text("\n".join(p2 + p3 + p1) + "\n")
    print(len(p1), "part1 rows,", len(p2), "part2 rows; lane_a.txt, lane_b.txt")


def cmd_coord(a):
    import subprocess
    n = int(subprocess.run("ps -eo args | grep -c 'python experiments/[e]4_rkm_dressed_dynamics.py'", shell=True, capture_output=True, text=True).stdout.strip() or 0)
    doc = dict(agent="clln_edges_rkm_dressed_agent",
               task="clln-edges E4 (task clln-e4-rkm-dressed-dynamics): the dressed description in training, the split-beta correction, the hot-layer onset; CPU only, two single-thread lanes on logical cores 28 and 29, no GPU process",
               proc_pattern="e4_rkm_dressed_dynamics.py", updated=utcnow(),
               using=dict(cpu_cores=min(n, 2), gpu_procs=0, gpu_note="none: CPU only by the brief"),
               granted_to_peer=dict(cpu_cores=30, gpu_procs=8, note="cores 28 and 29 only; every other core and the card are the peers'"),
               requests_to_peer=[], marginal_utility="low: rows are minutes each; two lanes suffice", status=a.note or "")
    jdump(doc, COORD); print("coord", COORD, "lanes", n)


def cmd_status(a):
    runs = sorted((ROOT / "runs").glob("*/log.txt")) if (ROOT / "runs").exists() else []
    done = [p.parent.name for p in runs if "done" in open(p).read()]
    p2 = sorted((ROOT / "part2").glob("p2_*.json")) if (ROOT / "part2").exists() else []
    p3 = sorted((ROOT / "part3").glob("*.json")) if (ROOT / "part3").exists() else []
    claims = sorted((ROOT / "claims").glob("*.claim")) if (ROOT / "claims").exists() else []
    print(f"part1 {len(done)} of {len(part1_rows())} done; part2 {len(p2)} of {len(p2_rows())}; part3 {len(p3)} files; claims {[c.stem for c in claims]}")


def main(argv=None):
    p = argparse.ArgumentParser(); sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("declare"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.set_defaults(fn=cmd_amend)
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+", default=["a100", "a250"]); s.set_defaults(fn=cmd_bench)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True); s.add_argument("--arm", required=True); s.add_argument("--seed", type=int, required=True)
    s.add_argument("--steps", type=int, default=None); s.add_argument("--tag", default=""); s.add_argument("--fresh", action="store_true"); s.set_defaults(fn=cmd_run)
    s = sub.add_parser("part2"); s.add_argument("--row", nargs="+", required=True); s.add_argument("--fresh", action="store_true"); s.set_defaults(fn=cmd_part2)
    s = sub.add_parser("part3"); s.add_argument("--theory-only", action="store_true"); s.add_argument("--rows", nargs="*", default=None); s.add_argument("--fresh", action="store_true"); s.set_defaults(fn=cmd_part3)
    s = sub.add_parser("xchi"); s.add_argument("--shape", required=True); s.add_argument("--seed", type=int, default=0); s.add_argument("--step", type=int, required=True); s.set_defaults(fn=cmd_xchi)
    s = sub.add_parser("queue"); s.set_defaults(fn=cmd_queue)
    s = sub.add_parser("coord"); s.add_argument("--note", default=""); s.set_defaults(fn=cmd_coord)
    s = sub.add_parser("status"); s.set_defaults(fn=cmd_status)
    for name in ("analyze", "figures"):
        s = sub.add_parser(name); s.set_defaults(fn=lambda a, n=name: __import__("experiments.e4_rkm_dressed_dynamics_analysis", fromlist=[n]).__dict__["cmd_" + n](a))
    a = p.parse_args(argv); a.fn(a)


if __name__ == "__main__":
    main()
