"""Part 2 of task clln-e4-rkm-dissip-theory: Baiesi and Rosso's bipartite non-reciprocal generative chain (arXiv:2512.11415) as a LITERATURE CONTROL.

NOT a machine of this project: nothing here is trained by the contrastive local rule; the arms are the published model and its constrained twin, trained
by THEIR approximate likelihood gradient (their Sec. III, eqs. 13 to 17), to test whether the sign of their entropy production through training is the
property of their unconstrained non-reciprocity (w and w-bar independent) or of likelihood training on a non-reversible bipartite chain as such.

The model ({0,1} units, their notation): x in {0,1}^D, z in {0,1}^L; A_zx = p(x | z) = prod_i sigmoid((w z + a)_i)^{x_i} (1 - ...)^{1 - x_i} with w (D, L);
A_xz = p(z | x) = prod_al sigmoid((wbar x + abar)_al)^{z_al} ... with wbar (L, D). The chain alternates x'(t) -> z(t) -> x'(t+1).
The gradient (their eqs. 16a to 16d with the centering of eq. 17), per data point x, over the persistent chain's samples (x'(t), z(t)), t < T, with the
self-normalized importance weights om_t(x) = A_{z(t) x} / sum_t A_{z(t) x}:
    d/dw_{j be} = sum_t om_t (x_j - mu_{x_j | z(t)}) z(t)_be,            d/da_j = sum_t om_t (x_j - mu_{x_j | z(t)}),
    d/dwbar_{be j} = sum_t om_t (z(t)_be - mu_{z_be | x'(t)}) (x'(t)_j - <x_j>_data),   d/dabar_be = sum_t om_t (z(t)_be - mu_{z_be | x'(t)}),
averaged over the minibatch, ascended with RMSprop; the chain persists across updates (PCD); T = 40 double steps, minibatch 10 to 50 linear over 120 epochs
of 30 steps; init wbar = 0, abar = 0, a = 0, w ~ N(0, sigma0^2) with sigma0 = 2 / sqrt(D + L) (their appendix A1).
The TIED arm: wbar = c w^T with c = sqrt(L / D), the two-temperature constraint of this thread's chain at the shape (N_v = D, N_h = L): in +-1 spin variables the
hidden conditional's inverse temperature is c times the visible's (beta_h / beta_v = g_h / g_v = sqrt(N_h / N_v) on the shared matrix); the gradient through the
tie is dL/dw + c (dL/dwbar)^T; abar and a free. On (10, 10) the tied arm is an ordinary RBM in detailed balance (sigma = 0 exactly): the noise floor of the estimators.

Observables per checkpoint (every 30 updates): (a) sigma_BR, their eq. 29 on the composed chain of the SMALL layer (M = Abar A on the hidden states when L <= 10,
K = A Abar on the visible states when D <= 10), M's rows estimated by S samples of the other layer per state, p stationary by the direct solve; (b) the full
alternating chain's entropy production per sweep sigma = <(z' - z) . phibar(x)> + <(x' - x) . phi(z')> (the log conditional ratios of the two half steps; 128
persistent chains x 300 sweeps, burn 75, the control variate G = x . w z + z . wbar x whose change has mean zero), its flips per sweep and per flip, (c) the
ordered energy e = sum_k m_{v,k} m_{h,k} over the data's two planted modes (u_k the modes' unit vectors in spin space, v_k = normalize(wbar u_k) their hidden
images; |m| per chain) and the frozen fraction f, (d) the exact log-likelihood of the data through the small layer's stationary distribution.
"""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm                                                  # noqa: E402

torch.set_num_threads(1)
torch.set_default_dtype(torch.float64)

BR_SHAPES = [(32, 8), (8, 32), (10, 10)]
BR_ARMS = ("free", "tied")
BR_SEEDS = (0, 1, 2)
EPOCHS = 120; STEPS_PER_EPOCH = 30; T_CHAIN = 40; N_MIN, N_MAX = 10, 50
CHAINS = 128; SWEEPS = 300; BURN = 75; S_ROWS = 4000; BR_EVERY = 60     # sigma_BR (the composed chain) every BR_EVERY updates, the chain observables every 30


def jdump(obj, p):
    from experiments.e4_rkm_dissip_theory import jdump as _j
    _j(obj, p)


def root():
    from experiments.e4_rkm_dissip_theory import ROOT
    return ROOT / "br"


def now():
    from experiments.e4_rkm_dissip_theory import now as _n
    return _n()


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def br_data(D, seed=0):
    """The planted two-mode set in {0,1}: rkm.PlantedData(n_v = D, c = (0.6, 0.5), noise 0.6, 10000 rows); returns x (10000, D) in {0,1}, the modes' unit
    vectors in spin space and the data report."""
    P = rkm.PlantedData(n_v=D, c=(0.6, 0.5), noise=0.6, n_samples=10000, seed=seed).generate()
    s = P["spins"]; x = (s + 1) / 2
    xi = P["xi"]; u = xi / np.linalg.norm(xi, axis=1, keepdims=True)           # (2, D) unit vectors
    S = s.T @ s / s.shape[0]; lam = np.sort(np.linalg.eigvalsh(S))[::-1]
    return dict(x=torch.tensor(x), u=u, mean=x.mean(0), top_eig=lam[:4].tolist(), m_data=[float(np.abs(s @ uk).mean() / math.sqrt(D)) for uk in u])


# ---------------------------------------------------------------------------------------------------------------------
# the model
# ---------------------------------------------------------------------------------------------------------------------
class BRModel:
    def __init__(self, D, L, arm, seed, lr):
        self.D, self.L, self.arm = D, L, arm
        g = torch.Generator().manual_seed(seed)
        sigma0 = 2.0 / math.sqrt(D + L)
        self.w = torch.randn(D, L, generator=g) * sigma0
        self.a = torch.zeros(D); self.abar = torch.zeros(L)
        self.c = math.sqrt(L / D)
        self.wbar_free = torch.zeros(L, D) if arm == "free" else None
        params = [self.w, self.a, self.abar] + ([self.wbar_free] if arm == "free" else [])
        for p in params:
            p.requires_grad_(False)
        self.params = params
        self.opt_state = [torch.zeros_like(p) for p in params]
        self.lr = lr; self.rms_alpha = 0.9; self.rms_eps = 1e-8
        self.gen = torch.Generator().manual_seed(10_000 + seed)

    @property
    def wbar(self):
        return self.wbar_free if self.arm == "free" else self.c * self.w.T

    # conditionals
    def phi_x(self, z):            # (B, D) field on x given z
        return z @ self.w.T + self.a[None]

    def phi_z(self, x):            # (B, L) field on z given x
        return x @ self.wbar.T + self.abar[None]

    def sample_x(self, z, gen):
        p = torch.sigmoid(self.phi_x(z)); return (torch.rand(p.shape, generator=gen) < p).double()

    def sample_z(self, x, gen):
        p = torch.sigmoid(self.phi_z(x)); return (torch.rand(p.shape, generator=gen) < p).double()

    def log_A_zx(self, z, x):
        """ln p(x | z) for every pair: z (T, L), x (N, D) -> (N, T)."""
        phi = self.phi_x(z)                                           # (T, D)
        lp1 = torch.nn.functional.logsigmoid(phi); lp0 = torch.nn.functional.logsigmoid(-phi)
        return x @ lp1.T + (1 - x) @ lp0.T

    # the approximate likelihood gradient (their eqs. 16, 17) on a minibatch x (N, D) with the chain's samples xs (T, D), zs (T, L)
    def gradient(self, x, xs, zs, x_mean):
        logA = self.log_A_zx(zs, x)                                   # (N, T)
        om = torch.softmax(logA, dim=1)                               # self-normalized importance weights per data point
        mu_x = torch.sigmoid(self.phi_x(zs))                          # (T, D) mu_{x | z(t)}
        mu_z = torch.sigmoid(self.phi_z(xs))                          # (T, L) mu_{z | x'(t)}
        N = x.shape[0]
        # d/dw_{j be} = mean_n sum_t om_nt (x_nj - mu_tj) z_tbe
        gw = (x.T @ (om @ zs)) / N - (mu_x.T * om.sum(0)[None]) @ zs / N
        ga = (x.T @ om.sum(1)) / N - (mu_x.T @ om.sum(0)) / N
        xc = xs - x_mean[None]                                        # the centering trick on the fantasy visibles
        resid_z = zs - mu_z                                           # (T, L)
        wt = om.mean(0)                                               # (T,) the weights averaged over the minibatch
        gwbar = (resid_z * wt[:, None]).T @ xc                        # (L, D)
        gabar = (resid_z * wt[:, None]).sum(0)
        return gw, ga, gwbar, gabar

    def step(self, x, xs, zs, x_mean):
        gw, ga, gwbar, gabar = self.gradient(x, xs, zs, x_mean)
        if self.arm == "tied":
            gw = gw + self.c * gwbar.T
            grads = [gw, ga, gabar]
        else:
            grads = [gw, ga, gabar, gwbar]
        # RMSprop ascent
        for p, s, g in zip(self.params, self.opt_state, grads):
            s.mul_(self.rms_alpha).addcmul_(g, g, value=1 - self.rms_alpha)
            p.add_(self.lr * g / (s.sqrt() + self.rms_eps))

    def state(self):
        d = dict(w=self.w.clone(), a=self.a.clone(), abar=self.abar.clone(), wbar=self.wbar.clone())
        return d


# ---------------------------------------------------------------------------------------------------------------------
# observables
# ---------------------------------------------------------------------------------------------------------------------
def all_states01(n):
    idx = torch.arange(2 ** n)
    return ((idx[:, None] >> torch.arange(n)[None]) & 1).double()


def composed_small_chain(model, S=S_ROWS, gen=None):
    """The composed transition matrix on the SMALL layer's states and its stationary distribution: hidden chain M[z, z'] = sum_x p(x|z) p(z'|x) when L <= 10
    (rows by S samples x ~ p(x|z) and the exact p(z'|x) over all z'), else the visible chain K[x, x'] = sum_z p(z|x) p(x'|z)."""
    gen = gen or torch.Generator().manual_seed(777)
    if model.L <= model.D:
        Z = all_states01(model.L)                                      # (nz, L)
        n = Z.shape[0]; M = torch.zeros(n, n)
        chunk = max(1, int(2e6 // (S * max(model.D, model.L))))
        for i0 in range(0, n, chunk):
            z = Z[i0:i0 + chunk]                                      # (c, L)
            p = torch.sigmoid(model.phi_x(z))                         # (c, D)
            xs = (torch.rand(z.shape[0], S, model.D, generator=gen) < p[:, None, :]).double()   # (c, S, D)
            phz = xs @ model.wbar.T + model.abar[None, None]          # (c, S, L)
            lp1 = torch.nn.functional.logsigmoid(phz); lp0 = torch.nn.functional.logsigmoid(-phz)
            logP = lp1 @ Z.T + lp0 @ (1 - Z).T                        # (c, S, nz) ln p(z' | x_s)
            M[i0:i0 + chunk] = logP.exp().mean(1)
        layer = "hidden"; states = Z
    else:
        X = all_states01(model.D); n = X.shape[0]; M = torch.zeros(n, n)
        chunk = max(1, int(2e6 // (S * max(model.D, model.L))))
        for i0 in range(0, n, chunk):
            x = X[i0:i0 + chunk]
            p = torch.sigmoid(model.phi_z(x))                         # (c, L)
            zs = (torch.rand(x.shape[0], S, model.L, generator=gen) < p[:, None, :]).double()   # (c, S, L)
            phx = zs @ model.w.T + model.a[None, None]                # (c, S, D)
            lp1 = torch.nn.functional.logsigmoid(phx); lp0 = torch.nn.functional.logsigmoid(-phx)
            logP = lp1 @ X.T + lp0 @ (1 - X).T
            M[i0:i0 + chunk] = logP.exp().mean(1)
        layer = "visible"; states = X
    M = M / M.sum(1, keepdim=True)
    from clln_edges.rkm_noneq import stationary_of
    pi = stationary_of(M.numpy())
    return dict(M=M.numpy(), pi=pi, layer=layer, states=states)


def schnakenberg(M, pi):
    """Their eq. 29: sigma = sum_{z' < z} [p(z') M_{z'z} - p(z) M_{zz'}] ln(p(z') M_{z'z} / (p(z) M_{zz'})) per double step."""
    J = pi[:, None] * M                                               # J[z, z'] = p(z) M_{z z'}
    with np.errstate(divide="ignore", invalid="ignore"):
        A = (J - J.T) * np.log(np.where((J > 0) & (J.T > 0), J / np.where(J.T > 0, J.T, 1.0), 1.0))
    A[~np.isfinite(A)] = 0.0
    return float(0.5 * A.sum())


def self_transition(M):
    return float(np.trace(M) / M.shape[0])


def decorrelation_time(M):
    lam = np.linalg.eigvals(M); lam = np.sort(np.abs(lam))[::-1]
    l2 = lam[1] if lam.size > 1 else 0.0
    return float(-1.0 / math.log(l2)) if 0 < l2 < 1 else float("inf")


def loglik_data(model, comp, x):
    """The exact log-likelihood per data point through the small layer's stationary distribution: hidden chain: ln sum_z p(z) p(x | z); visible chain: ln pi(x)."""
    if comp["layer"] == "hidden":
        Z = comp["states"]; logA = model.log_A_zx(Z, x)             # (N, nz)
        lp = torch.logsumexp(logA + torch.log(torch.tensor(comp["pi"]) + 1e-300)[None], dim=1)
        return float(lp.mean())
    X = comp["states"]
    idx = (x @ (2 ** torch.arange(model.D)).double()).long()
    return float(np.log(comp["pi"][idx.numpy()] + 1e-300).mean())


def full_chain(model, x0, u, v, sweeps=SWEEPS, burn=BURN, gen=None):
    """The full alternating chain's entropy production per sweep (the half-step log conditional ratios), the flips, the magnetizations along the modes."""
    gen = gen or torch.Generator().manual_seed(4242)
    x = x0.clone(); B = x.shape[0]
    z = model.sample_z(x, gen)
    ut = torch.tensor(u.T); vt = torch.tensor(v.T)                    # (D, K), (L, K)
    sig = torch.zeros(B); dG = torch.zeros(B); fl_x = torch.zeros(B); fl_z = torch.zeros(B)
    mv = torch.zeros(B, ut.shape[1]); mh = torch.zeros(B, vt.shape[1]); n = 0
    G = lambda xx, zz: (xx * (zz @ model.w.T)).sum(1) + (zz * (xx @ model.wbar.T)).sum(1)
    for t in range(sweeps):
        phz = model.phi_z(x); pz = torch.sigmoid(phz)
        z_new = (torch.rand(pz.shape, generator=gen) < pz).double()
        s_h = ((z_new - z) * phz).sum(1)
        phx = model.phi_x(z_new); px = torch.sigmoid(phx)
        x_new = (torch.rand(px.shape, generator=gen) < px).double()
        s_v = ((x_new - x) * phx).sum(1)
        if t >= burn:
            sig += s_h + s_v; dG += G(x_new, z_new) - G(x, z)
            fl_z += (z_new != z).double().mean(1); fl_x += (x_new != x).double().mean(1)
            mv += (2 * x_new - 1) @ ut; mh += (2 * z_new - 1) @ vt; n += 1
        x, z = x_new, z_new
    sig /= n; dG /= n; fl_z /= n; fl_x /= n; mv /= n; mh /= n
    s_np = sig.numpy(); g_np = dG.numpy()
    c = float(np.cov(s_np, g_np)[0, 1] / max(np.var(g_np, ddof=1), 1e-300)) if np.var(g_np, ddof=1) > 0 else 0.0
    s_cv = s_np - c * g_np
    flips = float(fl_z.mean()) * model.L + float(fl_x.mean()) * model.D
    m_v = (mv.abs().mean(0) / math.sqrt(model.D)).numpy(); m_h = (mh.abs().mean(0) / math.sqrt(model.L)).numpy()
    return dict(sigma=float(s_cv.mean()), sigma_se=float(s_cv.std(ddof=1) / math.sqrt(B)), sigma_raw=float(s_np.mean()), flips=flips, flip_z=float(fl_z.mean()), flip_x=float(fl_x.mean()),
                per_flip=float(s_cv.mean()) / flips if flips > 0 else float("nan"), m_v=m_v.tolist(), m_h=m_h.tolist(), e=float((m_v * m_h).sum()),
                f=float((model.D * (m_v ** 2).sum() + model.L * (m_h ** 2).sum()) / (model.D + model.L)), x_end=x)


class NullView:
    """The sign-randomized null of a model: the same weight norms per entry with the low-rank (mode) structure destroyed and the biases zero: the paramagnetic
    baseline at the model's CURRENT scale (the weights grow through their training; the circuit's conductance normalization has no such drift)."""
    def __init__(self, model, gen):
        self.D, self.L, self.arm, self.c = model.D, model.L, model.arm, model.c
        sw = torch.where(torch.rand(model.w.shape, generator=gen) < 0.5, 1.0, -1.0)
        self.w = model.w * sw
        self.a = torch.zeros(model.D); self.abar = torch.zeros(model.L)
        if model.arm == "free":
            swb = torch.where(torch.rand(model.wbar.shape, generator=gen) < 0.5, 1.0, -1.0)
            self.wbar_free = model.wbar * swb
        else:
            self.wbar_free = None
    wbar = BRModel.wbar; phi_x = BRModel.phi_x; phi_z = BRModel.phi_z; sample_x = BRModel.sample_x; sample_z = BRModel.sample_z; log_A_zx = BRModel.log_A_zx


def checkpoint_obs(model, data, x_chain, step, comp_S=S_ROWS, with_BR=True):
    t0 = time.time()
    u = data["u"]
    wb = model.wbar.numpy()
    v = wb @ u.T                                                      # (L, K) hidden images of the modes
    v = (v / np.maximum(np.linalg.norm(v, axis=0, keepdims=True), 1e-12)).T
    fc = full_chain(model, x_chain, u, v)
    null = NullView(model, torch.Generator().manual_seed(999 + step))
    fn = full_chain(null, x_chain, u, v, gen=torch.Generator().manual_seed(4243))
    rec = dict(step=step, sigma=fc["sigma"], sigma_se=fc["sigma_se"], flips=fc["flips"], per_flip=fc["per_flip"], e=fc["e"], f=fc["f"], m_v=fc["m_v"], m_h=fc["m_h"],
               sigma_null=fn["sigma"], flips_null=fn["flips"], per_flip_null=fn["per_flip"], e_null=fn["e"],
               V0_h=float((model.wbar ** 2).sum(1).mean() / 4), V0_v=float((model.w ** 2).sum(1).mean() / 4),
               w_norm=float(model.w.norm()), wbar_norm=float(model.wbar.norm()), a_norm=float(model.a.norm()), abar_norm=float(model.abar.norm()),
               wbar_vs_cwT=float((model.wbar - model.c * model.w.T).norm() / max(float(model.wbar.norm()), 1e-12)))
    if with_BR:
        comp = composed_small_chain(model, S=comp_S)
        rec.update(sigma_BR=schnakenberg(comp["M"], comp["pi"]), small_layer=comp["layer"], self_transition=self_transition(comp["M"]), tau=decorrelation_time(comp["M"]),
                   loglik=loglik_data(model, comp, data["x"][:2000]))
        compn = composed_small_chain(null, S=comp_S, gen=torch.Generator().manual_seed(778))
        rec.update(sigma_BR_null=schnakenberg(compn["M"], compn["pi"]))
    rec["seconds"] = time.time() - t0
    return rec, fc["x_end"]


# ---------------------------------------------------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------------------------------------------------
def train_row(D, L, arm, seed, lr, out_dir, epochs=EPOCHS, steps_per_epoch=STEPS_PER_EPOCH, T=T_CHAIN, tag="", s_rows=None, br_every=None):
    s_rows = s_rows or S_ROWS; br_every = br_every or BR_EVERY
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rid = f"br_{D}_{L}_{arm}_s{seed}{tag}"
    p = out_dir / f"{rid}.json"
    data = br_data(D)
    model = BRModel(D, L, arm, seed, lr)
    gen = torch.Generator().manual_seed(20_000 + seed)
    x_mean = data["x"].mean(0)
    xs_persist = (torch.rand(1, D, generator=gen) < 0.5).double()    # one persistent chain, as theirs
    x_chain = (torch.rand(CHAINS, D, generator=gen) < 0.5).double()  # the recording chains (persistent across checkpoints)
    n_data = data["x"].shape[0]; total = epochs * steps_per_epoch
    recs = []; t0 = time.time()
    rec, x_chain = checkpoint_obs(model, data, x_chain, 0, comp_S=s_rows, with_BR=True); recs.append(rec)
    print(f"{rid} step 0 sigma_BR {rec['sigma_BR']:.4f} (null {rec['sigma_BR_null']:.4f}) sigma {rec['sigma']:.3f} (null {rec['sigma_null']:.3f}) e {rec['e']:.3f} ll {rec['loglik']:.3f}", flush=True)
    for step in range(1, total + 1):
        N = int(round(N_MIN + (N_MAX - N_MIN) * (step - 1) / max(total - 1, 1)))
        idx = torch.randint(0, n_data, (N,), generator=gen)
        xb = data["x"][idx]
        # the persistent chain: T double steps from the last fantasy state
        xs = []; zs = []; xc = xs_persist
        for t in range(T):
            zc = model.sample_z(xc, gen); xs.append(xc); zs.append(zc); xc = model.sample_x(zc, gen)
        xs_persist = xc
        xs = torch.cat(xs, 0); zs = torch.cat(zs, 0)
        model.step(xb, xs, zs, x_mean)
        if step % steps_per_epoch == 0:
            with_BR = (step % br_every == 0) or step == total
            rec, x_chain = checkpoint_obs(model, data, x_chain, step, comp_S=s_rows, with_BR=with_BR); recs.append(rec)
            if with_BR and (step // br_every) % max(1, 600 // br_every) == 0:
                print(f"{rid} step {step} sigma_BR {rec['sigma_BR']:.4f} (null {rec['sigma_BR_null']:.4f}) sigma {rec['sigma']:.3f} (null {rec['sigma_null']:.3f}) per_flip {rec['per_flip']:.4f} e {rec['e']:.3f} f {rec['f']:.3f} "
                      f"ll {rec['loglik']:.3f} |w| {rec['w_norm']:.2f} |wbar| {rec['wbar_norm']:.2f} {time.time() - t0:.0f}s", flush=True)
    out = dict(id=rid, D=D, L=L, arm=arm, seed=seed, lr=lr, epochs=epochs, steps_per_epoch=steps_per_epoch, T=T, n_min=N_MIN, n_max=N_MAX, chains=CHAINS, sweeps=SWEEPS, burn=BURN, S_rows=s_rows, br_every=br_every,
               c_tie=model.c, data=dict(top_eig=data["top_eig"], m_data=data["m_data"]), records=recs, seconds=time.time() - t0, written=now(),
               label="LITERATURE CONTROL (Baiesi and Rosso 2025 model and training), not a machine of this project")
    jdump(out, p); print("done", p, f"{time.time() - t0:.0f}s", flush=True)
    return out


def cmd_br_run(a):
    for shape in a.shapes:
        D, L = (int(x) for x in shape.split("_"))
        for arm in a.arms:
            for seed in a.seeds:
                p = root() / "runs" / f"br_{D}_{L}_{arm}_s{seed}{a.tag}.json"
                if p.exists() and not a.force:
                    print("exists", p); continue
                train_row(D, L, arm, seed, a.lr, root() / "runs", epochs=a.epochs, tag=a.tag, s_rows=a.s_rows, br_every=a.br_every)


def cmd_br_queue(a):
    """One lane over the declared rows with mkdir claims (several lanes may run this)."""
    claims = root() / "claims"; claims.mkdir(parents=True, exist_ok=True)
    for (D, L) in BR_SHAPES:
        for seed in BR_SEEDS:
            for arm in BR_ARMS:
                key = f"br_{D}_{L}_{arm}_s{seed}"
                p = root() / "runs" / f"{key}.json"
                if p.exists():
                    continue
                try:
                    os.mkdir(claims / key)
                except FileExistsError:
                    continue
                print(f"[{now()}] claim {key}", flush=True)
                train_row(D, L, arm, seed, a.lr, root() / "runs")


def br_summary():
    rows = {}
    for p in sorted((root() / "runs").glob("br_*.json")):
        d = jload(p); R = d["records"]
        RB = [r for r in R if "sigma_BR" in r]
        st = np.array([r["step"] for r in R]); sg = np.array([r["sigma"] for r in R]); pf = np.array([r["per_flip"] for r in R]); sn = np.array([r["sigma_null"] for r in R]); pfn = np.array([r["per_flip_null"] for r in R])
        stb = np.array([r["step"] for r in RB]); sb = np.array([r["sigma_BR"] for r in RB]); sbn = np.array([r["sigma_BR_null"] for r in RB]); ll = np.array([r["loglik"] for r in RB])
        e = np.array([r["e"] for r in R]); f = np.array([r["f"] for r in R]); fl = np.array([r["flips"] for r in R])
        half = st >= st[-1] / 2; halfb = stb >= stb[-1] / 2
        def slope(y, x=st, h=half):
            A = np.vstack([x[h], np.ones(h.sum())]).T; c, *_ = np.linalg.lstsq(A, y[h], rcond=None); return float(c[0] * (x[-1] - x[-1] / 2))
        # the null is one sign draw per checkpoint and fluctuates by a factor 2 between draws (the weights' scale changes slowly): smooth it by a running
        # median over 7 checkpoints before taking the ratios
        def runmed(y, w=7):
            y = np.asarray(y, dtype=float); out = np.empty_like(y)
            for i in range(y.size):
                lo = max(0, i - w // 2); hi = min(y.size, i + w // 2 + 1); out[i] = np.median(y[lo:hi])
            return out
        sn_s = runmed(sn); pfn_s = runmed(pfn); sbn_s = runmed(sbn, 5)
        # a detailed-balance arm (the tied diagonal) has sigma = 0 on both the model and the null: its ratios are undefined, not numbers
        db = abs(sg).max() < 1e-2 and abs(sn).max() < 1e-2
        ratio = sg / np.where(sn_s > 1e-3, sn_s, np.nan) if not db else np.full_like(sg, np.nan); ratio_pf = pf / np.where(pfn_s > 1e-6, pfn_s, np.nan) if not db else np.full_like(pf, np.nan)
        ratio_br = sb / np.where(sbn_s > 0, sbn_s, np.nan)
        from experiments.e4_rkm_dissip_theory import fit_k
        rows[d["id"]] = dict(D=d["D"], L=d["L"], arm=d["arm"], seed=d["seed"], small_layer=R[0]["small_layer"],
                             sigma_BR=dict(init=float(sb[0]), max=float(sb.max()), end=float(sb[-1]), second_half_change=slope(sb, stb, halfb), end_over_max=float(sb[-1] / sb.max()) if sb.max() > 0 else None,
                                           null_end=float(sbn_s[-1]), null_max=float(sbn.max()), end_over_null=float(ratio_br[-1]) if np.isfinite(ratio_br[-1]) else None,
                                           ratio_to_null_second_half_change=slope(np.nan_to_num(ratio_br, nan=0.0), stb, halfb), ratio_to_null_max=float(np.nanmax(ratio_br)) if np.isfinite(ratio_br).any() else None),
                             detailed_balance=bool(db),
                             sigma=dict(init=float(sg[0]), end=float(sg[-1]), end_over_init=float(sg[-1] / sg[0]) if abs(sg[0]) > 1e-6 else None, second_half_change=slope(sg), k_on_e=fit_k(e, sg / sg[0])["k"] if abs(sg[0]) > 1e-6 else None,
                                        per_spin_init=float(sg[0] / (d["D"] + d["L"])), per_spin_end=float(sg[-1] / (d["D"] + d["L"])), null_end=float(sn_s[-1]), ratio_to_null_init=float(ratio[0]) if np.isfinite(ratio[0]) else None,
                                        ratio_to_null_end=float(ratio[-1]) if np.isfinite(ratio[-1]) else None, k_on_e_ratio=fit_k(e, ratio)["k"], second_half_change_ratio=slope(np.nan_to_num(ratio, nan=0.0)) if not db else None),
                             per_flip=dict(init=float(pf[0]), end=float(pf[-1]), end_over_init=float(pf[-1] / pf[0]) if abs(pf[0]) > 1e-9 else None, second_half_change=slope(pf), k_on_e=fit_k(e, pf / pf[0])["k"] if abs(pf[0]) > 1e-9 else None,
                                           ratio_to_null_end=float(ratio_pf[-1]) if np.isfinite(ratio_pf[-1]) else None, k_on_e_ratio=fit_k(e, ratio_pf)["k"], second_half_change_ratio=slope(np.nan_to_num(ratio_pf, nan=0.0)) if not db else None),
                             flips=dict(init=float(fl[0]), end=float(fl[-1]), end_over_init=float(fl[-1] / fl[0]), k_on_f=fit_k(f, fl / fl[0])["k"]),
                             e=dict(init=float(e[0]), end=float(e[-1]), max=float(e.max())), f=dict(end=float(f[-1])), loglik=dict(init=float(ll[0]), end=float(ll[-1]), max=float(ll.max())),
                             two_e_minus_f_end=float(2 * e[-1] - f[-1]), self_transition_end=R[-1]["self_transition"], tau_end=R[-1]["tau"], wbar_vs_cwT_end=R[-1]["wbar_vs_cwT"],
                             series=dict(step=st.tolist(), step_BR=stb.tolist(), sigma_BR=sb.tolist(), sigma_BR_null=sbn.tolist(), sigma_BR_null_smoothed=sbn_s.tolist(), sigma=sg.tolist(), sigma_null=sn.tolist(), sigma_null_smoothed=sn_s.tolist(), ratio=ratio.tolist(), ratio_pf=ratio_pf.tolist(), ratio_br=ratio_br.tolist(), per_flip=pf.tolist(), per_flip_null=pfn.tolist(), e=e.tolist(), f=f.tolist(), loglik=ll.tolist(), flips=fl.tolist()))
    groups = {}
    from experiments.e4_rkm_dissip_theory import gstats
    for r in rows.values():
        key = f"{r['D']}_{r['L']}_{r['arm']}"
        g = groups.setdefault(key, dict(D=r["D"], L=r["L"], arm=r["arm"], ids=[]))
        g["ids"].append(f"br_{r['D']}_{r['L']}_{r['arm']}_s{r['seed']}")
    for key, g in groups.items():
        rs = [rows[i] for i in g["ids"]]
        g["n"] = len(rs)
        g["sigma_BR_end"] = gstats([r["sigma_BR"]["end"] for r in rs]); g["sigma_BR_max"] = gstats([r["sigma_BR"]["max"] for r in rs]); g["sigma_BR_init"] = gstats([r["sigma_BR"]["init"] for r in rs])
        g["sigma_BR_second_half_change"] = gstats([r["sigma_BR"]["second_half_change"] for r in rs]); g["n_BR_rising_second_half"] = int(sum(1 for r in rs if r["sigma_BR"]["second_half_change"] > 0))
        g["sigma_BR_null_end"] = gstats([r["sigma_BR"]["null_end"] for r in rs]); g["sigma_BR_end_over_null"] = gstats([r["sigma_BR"]["end_over_null"] for r in rs])
        g["sigma_BR_ratio_max"] = gstats([r["sigma_BR"]["ratio_to_null_max"] for r in rs]); g["n_BR_ratio_rising_second_half"] = int(sum(1 for r in rs if r["sigma_BR"]["ratio_to_null_second_half_change"] > 0))
        g["sigma_ratio_to_null_init"] = gstats([r["sigma"]["ratio_to_null_init"] for r in rs]); g["sigma_ratio_to_null_end"] = gstats([r["sigma"]["ratio_to_null_end"] for r in rs])
        g["sigma_k_on_e_ratio"] = gstats([r["sigma"]["k_on_e_ratio"] for r in rs]); g["n_sigma_ratio_falling_second_half"] = int(sum(1 for r in rs if r["sigma"]["second_half_change_ratio"] is not None and r["sigma"]["second_half_change_ratio"] < 0))
        g["n_detailed_balance"] = int(sum(1 for r in rs if r.get("detailed_balance")))
        g["per_flip_ratio_to_null_end"] = gstats([r["per_flip"]["ratio_to_null_end"] for r in rs]); g["per_flip_k_on_e_ratio"] = gstats([r["per_flip"]["k_on_e_ratio"] for r in rs])
        g["n_per_flip_ratio_falling_second_half"] = int(sum(1 for r in rs if r["per_flip"]["second_half_change_ratio"] is not None and r["per_flip"]["second_half_change_ratio"] < 0))
        g["sigma_end_over_init"] = gstats([r["sigma"]["end_over_init"] for r in rs]); g["sigma_second_half_change"] = gstats([r["sigma"]["second_half_change"] for r in rs])
        g["n_sigma_falling_second_half"] = int(sum(1 for r in rs if r["sigma"]["second_half_change"] < 0)); g["sigma_k_on_e"] = gstats([r["sigma"]["k_on_e"] for r in rs])
        g["sigma_abs_max"] = gstats([max(abs(x) for x in r["series"]["sigma"]) for r in rs])
        g["per_flip_end_over_init"] = gstats([r["per_flip"]["end_over_init"] for r in rs]); g["per_flip_second_half_change"] = gstats([r["per_flip"]["second_half_change"] for r in rs])
        g["n_per_flip_falling_second_half"] = int(sum(1 for r in rs if r["per_flip"]["second_half_change"] < 0)); g["per_flip_k_on_e"] = gstats([r["per_flip"]["k_on_e"] for r in rs])
        g["flips_k_on_f"] = gstats([r["flips"]["k_on_f"] for r in rs]); g["e_end"] = gstats([r["e"]["end"] for r in rs]); g["f_end"] = gstats([r["f"]["end"] for r in rs])
        g["two_e_minus_f_end"] = gstats([r["two_e_minus_f_end"] for r in rs]); g["loglik_end"] = gstats([r["loglik"]["end"] for r in rs]); g["loglik_init"] = gstats([r["loglik"]["init"] for r in rs])
        g["sigma_per_spin_end"] = gstats([r["sigma"]["per_spin_end"] for r in rs]); g["sigma_per_spin_init"] = gstats([r["sigma"]["per_spin_init"] for r in rs])
        g["self_transition_end"] = gstats([r["self_transition_end"] for r in rs]); g["tau_end"] = gstats([r["tau_end"] for r in rs if np.isfinite(r["tau_end"])])
    return dict(rows={k: {kk: vv for kk, vv in v.items() if kk != "series"} for k, v in rows.items()}, groups=groups, series={k: v["series"] for k, v in rows.items()})


def jload(p):
    from experiments.e4_rkm_dissip_theory import jload as _l
    return _l(p)


def cmd_br_analyze(a):
    s = br_summary(); jdump(dict(summary=s, written=now()), root() / "br_analysis.json")
    for key, g in s["groups"].items():
        print(f"{key:14s} n {g['n']} db {g['n_detailed_balance']} sigma_BR init {g['sigma_BR_init']['mean']:.4f} max {g['sigma_BR_max']['mean']:.4f} end {g['sigma_BR_end']['mean']:.4f} null {g['sigma_BR_null_end']['mean']:.4f} 2nd-half d {g['sigma_BR_second_half_change']['mean']:+.4f} ({g['n_BR_rising_second_half']} rising) | "
              f"sigma end/init {(g['sigma_end_over_init'] or {}).get('mean', float('nan')):.3f} /null {(g['sigma_ratio_to_null_end'] or {}).get('mean', float('nan')):.3f} k_e(ratio) {(g['sigma_k_on_e_ratio'] or {}).get('mean', float('nan')):.2f} ({g['n_sigma_ratio_falling_second_half']} falling) | "
              f"per flip /null {(g['per_flip_ratio_to_null_end'] or {}).get('mean', float('nan')):.3f} k {(g['per_flip_k_on_e_ratio'] or {}).get('mean', float('nan')):.2f} ({g['n_per_flip_ratio_falling_second_half']} falling) | flips k_f {g['flips_k_on_f']['mean']:.2f} | e end {g['e_end']['mean']:.3f} f {g['f_end']['mean']:.3f} | ll {g['loglik_init']['mean']:.2f} -> {g['loglik_end']['mean']:.2f}")


def add_parsers(sub):
    s = sub.add_parser("br_run"); s.add_argument("--shapes", nargs="+", default=["32_8"]); s.add_argument("--arms", nargs="+", default=list(BR_ARMS)); s.add_argument("--seeds", nargs="+", type=int, default=[0])
    s.add_argument("--lr", type=float, default=0.01); s.add_argument("--epochs", type=int, default=EPOCHS); s.add_argument("--tag", default=""); s.add_argument("--force", action="store_true")
    s.add_argument("--s-rows", type=int, default=None); s.add_argument("--br-every", type=int, default=None); s.set_defaults(fn=cmd_br_run)
    s = sub.add_parser("br_queue"); s.add_argument("--lr", type=float, default=0.01); s.set_defaults(fn=cmd_br_queue)
    s = sub.add_parser("br_analyze"); s.set_defaults(fn=cmd_br_analyze)
