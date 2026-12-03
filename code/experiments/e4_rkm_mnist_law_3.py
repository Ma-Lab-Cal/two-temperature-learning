"""Task clln-e4-rkm-mnist-law-3: the end-state heat from W alone, and a second ordered direction on MNIST (2026-10-28: "the entropy
production thread and dissipation per flip thread ... keep progressing on it"; the follow-up scout's and the basis-free scout's first recommendations,
docs/E4_PHASE.md Parts AL and AP).

Part 1  the end-state heat from W alone. For the centered rows' end-state W of the follow-up scout (results/e4_rkm_mnist_law_2/runs/, the stored
        snapshots) the finite-size chapter's reduced chain is applied PER PAIR in the ordered background: each of the top eight singular pairs gets
        the one-mode two-step chain of its two amplitudes (A_v = u_k . v, A_h = v_k . h) with the realized per-node profile (g_j lambda_k V_jk), the
        ordered state's per-node mean arguments mu_j (the first mode frozen), each node's bulk field variance from every OTHER direction (the
        linear response of the whole map at the ordered state's slopes, Part AO's coherent loop in per-node form, with the other tracked pairs'
        variances replaced by their own chains), the exact erf maps and the projection's conditional noise sum_j V_jk^2 (1 - m_j^2); the pairs'
        chains and the bulk are iterated to a joint fixed point (`predict_row`). Two variants: M (the ordered state's mu_j from the node chain at the
        end state) and W (mu_j from the mean-field fixed point of W alone). The predicted chi_k are compared with the basis-free scout's measured
        within-chain pair variances, the predicted per-node field variances (the fixed point's, and Part X's critical term fed with the predicted
        chi_k) with the node chain's, and the heat (the Gaussian form with the predicted variances) with the measured Q / Q_0.
Part 2  a second ordered direction on MNIST: two protocols at the 0.1x rate on (49, 196) and (196, 784), the circuit, two seeds each, 150000 updates,
        the follow-up scout's recording (the basis-free count at every chi checkpoint): (a) arm `paper_mf`, the mean direction cancelled by FIXED
        comparator offsets on both layers computed once from the data at the init (a declared preprocessing of the FIELD of this scout alone, not of
        the data; the landed binarization), (b) datasets `mnist7s` / `mnist14s`, the landed binarization centered in SPIN space: for every pixel a
        random fraction of its majority-valued entries flipped so that its mean is zero (for a constant pixel a random half of the images), drawn once
        with a declared seed (a declared preprocessing of this scout alone, labelled so in every file). Every parameter is trained by the published
        one-sided contrastive rule and nothing else.

Commands (results under results/e4_rkm_mnist_law_3/): data, declare, amend, rows, run, bench, part1, analyze, figures, coord, status.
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
from scipy.special import erf, erfinv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from clln_edges import rkm  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments import e4_rkm_bachtis as B  # noqa: E402
from experiments import e4_rkm_basisfree as BF  # noqa: E402
from experiments import e4_rkm_collapse as C  # noqa: E402
from experiments import e4_rkm_disorder as Dz  # noqa: E402
from experiments import e4_rkm_dissipation as D  # noqa: E402
from experiments import e4_rkm_mnist_law as ML  # noqa: E402
from experiments import e4_rkm_mnist_law_2 as ML2  # noqa: E402
from experiments import e4_rkm_noneq as NQ  # noqa: E402

EXP = "e4_rkm_mnist_law_3"
ROOT = results_dir(EXP)
LAW2 = results_dir("e4_rkm_mnist_law_2")
BFROOT = results_dir("e4_rkm_basisfree")
LAW2_ARRAYS = Path(os.environ.get("CLLN_LAW2_ARRAYS", "results/e4_rkm_mnist_law_2"))   # the follow-up scout's untracked arrays
BF_ARRAYS = Path(os.environ.get("CLLN_BF_ARRAYS", "results/e4_rkm_basisfree"))        # the basis-free scout's untracked arrays
COORD = Path("coord/clln_edges_rkm_mnist_law_3_agent.json")
utcnow, jdump, jload, log = base.utcnow, base.jdump, base.jload, base.log
N_PAIRS = ML.N_PAIRS
E_ON = ML.E_ON
SQRT2PI = math.sqrt(2.0 / math.pi)
FLIP_SEED = 2026                        # the spin-centering draw (declared)
M_CLIP = 0.99                           # the visible offset's clip on the data mean (a pixel with |m| above it is treated as |m| = 0.99: an offset of 2.33 sigma_t)
STEPS3 = ML2.STEPS2                     # 150000
CHI_SCHEDULE3 = ML2.CHI_SCHEDULE2       # the follow-up scout's 300 checkpoints
# the spin-centered sets (DECLARED PREPROCESSING OF THIS SCOUT ONLY)
SPIN_CENTERED = {"mnist7s": dict(kind="mnist", pool=4, n_v=49, spin_centered=True, base="mnist7", flip_seed=FLIP_SEED),
                 "mnist14s": dict(kind="mnist", pool=2, n_v=196, spin_centered=True, base="mnist14", flip_seed=FLIP_SEED)}
SHAPES = {"m7s_h196": ("mnist7s", 196), "m14s_h784": ("mnist14s", 784), "m7_h196": ("mnist7", 196), "m14_h784": ("mnist14", 784)}
NEW_ARMS = {"paper_mf": dict(model="rkm", law="linear", form="binarized", rule="local", meanfix=True)}
PROTOCOLS = {"a_meanfix": ("paper_mf", {"m7": "m7_h196", "m14": "m14_h784"}), "b_spincentered": ("paper", {"m7": "m7s_h196", "m14": "m14s_h784"})}
_ORIG = {}


def install():
    """The follow-up scout's machinery (and the scouts' under it) moved to this task's root; the spin-centered sets, the shapes and the mean-fix arm registered."""
    if _ORIG:
        return
    ML2.install()
    _ORIG.update(B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, Dz_ROOT=Dz.ROOT, NQ_ROOT=NQ.ROOT, ML_ROOT=ML.ROOT, ML_COORD=ML.COORD, ML2_ROOT=ML2.ROOT,
                 DATASETS=dict(C.DATASETS), ML_SHAPES=dict(ML.SHAPES), ML2_SHAPES=dict(ML2.SHAPES), ARMS=dict(C.ARMS), build_dataset=C.build_dataset)
    B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; Dz.ROOT = ROOT; NQ.ROOT = ROOT; ML.ROOT = ROOT; ML.COORD = COORD; ML2.ROOT = ROOT
    C.DATASETS.update(SPIN_CENTERED); ML.SHAPES.update(SHAPES); ML2.SHAPES.update(SHAPES); C.ARMS.update(NEW_ARMS)
    C.build_dataset = build_dataset


def restore():
    if not _ORIG:
        return
    B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; Dz.ROOT = _ORIG["Dz_ROOT"]; NQ.ROOT = _ORIG["NQ_ROOT"]
    ML.ROOT = _ORIG["ML_ROOT"]; ML.COORD = _ORIG["ML_COORD"]; ML2.ROOT = _ORIG["ML2_ROOT"]; C.build_dataset = _ORIG["build_dataset"]
    for k in list(C.DATASETS):
        if k not in _ORIG["DATASETS"]:
            del C.DATASETS[k]
    for k in list(ML.SHAPES):
        if k not in _ORIG["ML_SHAPES"]:
            del ML.SHAPES[k]
    for k in list(ML2.SHAPES):
        if k not in _ORIG["ML2_SHAPES"]:
            del ML2.SHAPES[k]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    ML2.restore()


# ---------------------------------------------------------------------------------------------------------------------
# data: the spin-centered sets
# ---------------------------------------------------------------------------------------------------------------------
def spin_center(spins, seed):
    """Per pixel, flip a random subset of the MAJORITY-valued entries so that the pixel's mean is zero to within one image: n_flip = round(|r - 1/2| n)
    entries of the majority value, drawn once per pixel from numpy default_rng(seed). A constant pixel gets a random half of the images flipped (the
    brief's wording); the minority entries (the informative strokes of a mostly dark pixel) are never touched. Returns the new spins and the flip mask."""
    S = np.asarray(spins, dtype=np.float64).copy(); n, N = S.shape
    rng = np.random.default_rng(seed); mask = np.zeros((n, N), dtype=bool)
    for i in range(N):
        r = float((S[:, i] > 0).mean())
        maj = -1.0 if r <= 0.5 else 1.0
        n_flip = int(round(abs(r - 0.5) * n))
        if n_flip == 0:
            continue
        cand = np.where(S[:, i] == maj)[0]
        pick = rng.choice(cand, n_flip, replace=False)
        S[pick, i] = -maj; mask[pick, i] = True
    return S, mask


def build_dataset(name):
    """The follow-up scout's builder (which carries the collapse scout's and the centered sets), plus the SPIN-CENTERED sets (DECLARED PREPROCESSING OF
    THIS SCOUT ONLY): the landed binarization of the same 6000-image draw with every pixel's mean brought to zero by `spin_center`."""
    spec = C.DATASETS[name]
    if not spec.get("spin_centered"):
        return _ORIG["build_dataset"](name)
    D0 = C.get_data(spec["base"])
    S, mask = spin_center(D0["spins"], int(spec["flip_seed"]))
    return dict(spins=S, indices=D0["indices"], labels=D0["labels"], flip_mask=mask, mean_before=D0["spins"].mean(0), mean_after=S.mean(0),
                preprocessing=np.array(f"spin-centered: the landed binarization ({spec['base']}) with a random fraction of each pixel's majority-valued entries "
                                       f"flipped so that every pixel's mean is zero (flip seed {spec['flip_seed']}; task clln-e4-rkm-mnist-law-3 only, never a headline input)"))


def cmd_data(a):
    import hashlib
    rep = {}
    for name in ("mnist7", "mnist14", "mnist7s", "mnist14s"):
        D = C.get_data(name); S = D["spins"]; p = C.data_path(name)
        m = S.mean(0); ce = D["cov_eig"]; mean_dir = D["mean"] / max(np.linalg.norm(D["mean"]), 1e-30)
        row = dict(n_samples=int(S.shape[0]), n_v=int(S.shape[1]), frac_on=float((S > 0).mean()), mean_abs=float(np.abs(m).mean()), mean_sq_per_pixel=float((m ** 2).mean()),
                   max_abs_mean=float(np.abs(m).max()), n_constant_pixels=int((np.abs(m) > 0.999).sum()), cov_eig_top8=ce[:8].tolist(), cov_eig_median=float(np.median(ce)),
                   gap_over_bulk=[float((ce[i] - ce[i + 1]) / ce[base.K_MODES]) for i in range(base.K_MODES)], mean_norm=float(np.linalg.norm(D["mean"])),
                   sha256=hashlib.sha256(open(p, "rb").read()).hexdigest(), path=str(p), spin_centered=bool(C.DATASETS[name].get("spin_centered", False)),
                   preprocessing=(str(D["preprocessing"]) if "preprocessing" in D else "the collapse scout's binarization (pixels / 255 area-pooled, threshold 0.5)"))
        if "flip_mask" in D:
            row.update(flipped_fraction=float(D["flip_mask"].mean()), flipped_fraction_of_minus=float(D["flip_mask"][D["spins"] > 0].mean()) if (D["spins"] > 0).any() else None)
        rep[name] = row; print(name, json.dumps({k: v for k, v in row.items() if k not in ("cov_eig_top8",)}))
    jdump(rep, ROOT / "data" / "data_report.json")


def rates():
    """0.1x the collapse scout's sized rate on every set and arm (the follow-up scout's convention)."""
    r = ML2.RATE_FACTOR * jload(results_dir("e4_rkm_collapse") / "rates.json")["mnist7"]["paper"]
    return {ds: {arm: r for arm in list(ML2.ARMS) + list(NEW_ARMS)} for ds in list(C.DATASETS)}


# ---------------------------------------------------------------------------------------------------------------------
# the rows: the follow-up scout's NodeRun with the mean-fix offsets, the companion chain carrying them, and snapshots at every change of the basis-free count
# ---------------------------------------------------------------------------------------------------------------------
class ProtoRun(ML2.NodeRun):
    def __init__(self, *args, protocol="", **kw):
        super().__init__(*args, **kw)
        self.meanfix = bool(self.spec.get("meanfix", False)); self.protocol = protocol
        self._n_cvh_prev = 0; self._prev = None; self.count_steps = []
        info = dict(protocol=protocol, rate_factor=ML2.RATE_FACTOR, spin_centered=bool(C.DATASETS[self.dataset].get("spin_centered", False)), meanfix=self.meanfix,
                    preprocessing=("spin-centered data (declared, this scout only)" if C.DATASETS[self.dataset].get("spin_centered") else
                                   ("fixed comparator offsets cancelling the mean direction, computed once from the data at the init (a declared preprocessing of the field, this scout only)" if self.meanfix
                                    else "none")), snapshots="init, pair departures, every change of the basis-free count (with the previous checkpoint's W), end",
                    rule="the published one-sided contrastive rule on W, a, b; nothing else trained")
        if self.meanfix:
            info["offsets"] = self._install_meanfix()
        self.config["mnist_law_3"] = info
        jdump(self.config, self.dir / "config.json")

    def _install_meanfix(self):
        """Protocol (a): fixed per-comparator offsets t_q (volts) set ONCE from the data at the init and never trained. Visible: t_q,i = -sigma_t,v sqrt(2) erfinv(m_i)
        with m_i the data mean of pixel i (clipped to +-M_CLIP), so that the free comparator at zero relaxed voltage reproduces the data mean. Hidden: t_q,j the
        value at which the data-driven comparator's mean output is zero, <Phi((z_j - t) / sigma_t,h)>_data = 1/2 with z_j the relaxed hidden voltage of every data
        image at the init W (bisection). Both layers then see no mean-direction contrast at the init."""
        m = self.model; X = self.X; half = m.half
        ms = (X / half).mean(0).clamp(-M_CLIP, M_CLIP)
        sig_v = m.sigma_t(m.cfg.n_h, "v"); sig_h = m.sigma_t(m.cfg.n_v, "h")
        t_v = -sig_v * math.sqrt(2.0) * torch.erfinv(ms)
        with torch.no_grad():
            z = m.relax_y(X)                                                   # (n_data, N_h)
            lo = z.min(0).values - 6 * sig_h; hi = z.max(0).values + 6 * sig_h
            normal = torch.distributions.Normal(0.0, 1.0)
            for _ in range(60):
                mid = 0.5 * (lo + hi)
                p = normal.cdf((z - mid[None]) / sig_h).mean(0)
                hi = torch.where(p > 0.5, hi, mid); lo = torch.where(p > 0.5, mid, lo)
            t_h = 0.5 * (lo + hi)
            p_after = normal.cdf((z - t_h[None]) / sig_h).mean(0)
        m.t_q_h = t_h.to(device=m.device, dtype=m.dtype); m.t_q_v = t_v.to(device=m.device, dtype=m.dtype)
        np.savez(self.dir / "offsets.npz", t_q_h=t_h.numpy(), t_q_v=t_v.numpy(), data_mean=ms.numpy())
        return dict(sigma_t_h_V=sig_h, sigma_t_v_V=sig_v, t_q_h_rms_V=float(t_h.std()), t_q_h_mean_V=float(t_h.mean()), t_q_v_rms_V=float(t_v.std()), t_q_v_mean_V=float(t_v.mean()),
                    t_q_v_max_abs_V=float(t_v.abs().max()), hidden_mean_after_max_abs=float((2 * p_after - 1).abs().max()), n_pixels_clipped=int(((X / half).mean(0).abs() > M_CLIP).sum()),
                    data_mean_sq_per_pixel=float(((X / half).mean(0) ** 2).mean()), m_clip=M_CLIP)

    def chi_and_tau(self, U, k, V=None):
        W_now = self.model.W.detach().cpu().numpy().copy(); a_now = self.model.a.detach().cpu().numpy().copy(); b_now = self.model.b.detach().cpu().numpy().copy()
        if self.meanfix:
            ch = self.chain(); orig = Q.ProbitChain

            def shifted(*a_, **kw_):
                c = orig(*a_, **kw_); c.shift_h = ch.shift_h.clone(); c.shift_v = ch.shift_v.clone(); return c
            Q.ProbitChain = shifted
            try:
                out = super().chi_and_tau(U, k, V)
            finally:
                Q.ProbitChain = orig
        else:
            out = super().chi_and_tau(U, k, V)
        n = int(self._extra.get("n_modes_cvh", 0))
        if n != self._n_cvh_prev:
            if self._prev is not None:
                self.snaps.append(dict(step=int(self._prev["step"]), why=f"pre_count_{n}_at_{self._step}", W=self._prev["W"], a=self._prev["a"], b=self._prev["b"]))
            self._snap(self._step, f"count_{n}")
            self.count_steps.append(dict(step=int(self._step), n_modes_cvh=n, prev_step=(int(self._prev["step"]) if self._prev is not None else None),
                                         cvh_sv=[float(self._extra.get(f"cvh_sv{j + 1}", float("nan"))) for j in range(N_PAIRS)]))
            self._n_cvh_prev = n
        self._prev = dict(step=int(self._step), W=W_now, a=a_now, b=b_now)
        return out

    def save(self):
        super().save()
        if self.count_steps:
            jdump(dict(count_steps=self.count_steps), self.dir / "count_steps.json")


def make_run(shape, arm, seed, steps=None, tag="", protocol=""):
    ds, nh = ML2.shape_of(shape)
    sched = CHI_SCHEDULE3 if (steps or STEPS3) <= STEPS3 else CHI_SCHEDULE3 + [(steps, 2500)]
    S = ML2.run_setting(ds, nh, steps=steps or STEPS3, chi_schedule=sched)
    return ProtoRun(ds, arm, nh, seed, "cpu", S, rates(), steps=steps or STEPS3, tag=tag, every=25, companion_every=ML2.COMPANION_EVERY.get(nh, 1), protocol=protocol)


def row_list():
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    rows = d.get("plan", {}).get("rows") or []
    return [tuple(r) for r in rows]


def cmd_rows(a):
    print("\n".join(" ".join(str(x) for x in r) for r in row_list()))


def cmd_run(a):
    steps, tag = a.steps, a.tag
    if a.protocol.endswith("_e400k"):                     # amendment 2: the extended budget of the cheap shape (400000 updates, tag e400k)
        steps, tag = 400000, (a.tag or "e400k")
    r = make_run(a.shape, a.arm, a.seed, steps=steps, tag=tag, protocol=a.protocol)
    if (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id); return
    r.train()


def cmd_bench(a):
    out = {}
    for shape, arm in zip(a.shapes, a.arms):
        t0 = time.time()
        r = make_run(shape, arm, 0, steps=a.steps, tag="bench", protocol="bench")
        r.train()
        rows = [x for x in r.metrics if "t_rec" in x]
        out[f"{shape}_{arm}"] = dict(seconds=time.time() - t0, steps=a.steps, n_chi=len(rows), t_rec_mean=float(np.mean([x["t_rec"] for x in rows])), per_update_s=(time.time() - t0) / a.steps,
                                     offsets=r.config["mnist_law_3"].get("offsets"))
        print(json.dumps(out[f"{shape}_{arm}"], default=float))
    jdump(out, ROOT / "bench.json")


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the per-pair reduced chain in the ordered background
# ---------------------------------------------------------------------------------------------------------------------
_GHX, _GHW = np.polynomial.hermite_e.hermegauss(40); _GHW = _GHW / _GHW.sum()


def smoothed(mu, V):
    """A node whose link argument is mu + sqrt(V) zeta (zeta standard normal): the mean spin erf(mu / sqrt(2 (1 + V))), the exact Stein slope <exp(-a^2/2)> =
    exp(-mu^2 / (2 (1 + V))) / sqrt(1 + V), and the spin's conditional noise 1 - <erf(a / sqrt 2)^2> (Gauss-Hermite)."""
    mu = np.asarray(mu, float); V = np.maximum(np.asarray(V, float), 0.0)
    m = erf(mu / np.sqrt(2.0 * (1.0 + V)))
    sl = np.exp(-mu ** 2 / (2.0 * (1.0 + V))) / np.sqrt(1.0 + V)
    a = mu[..., None] + np.sqrt(V)[..., None] * _GHX
    r = 1.0 - (erf(a / math.sqrt(2.0)) ** 2 * _GHW).sum(-1)
    return m, sl, r


def stationary(M):
    A = M - np.eye(M.shape[0]); A[-1, :] = 1.0; b = np.zeros(M.shape[0]); b[-1] = 1.0
    p = np.linalg.solve(A, b); p = np.maximum(p, 0.0); return p / p.sum()


def pair_chain(k, U, S, V, gh, gv, mu_h, mu_v, Vh_ex, Vv_ex, Abar_v, Abar_h, chi_guess=(1.0, 1.0), n_grid=321, span=6.0):
    """The one-mode two-step chain of pair k in the ordered background: the visible amplitude A = u_k . v and the hidden amplitude Bh = v_k . h. Given A, hidden node
    j sees the argument mu_j + psi_j (A - Abar_v) plus its bulk field of variance Vh_ex,j (every other direction), psi_j = g_j lambda_k V_jk; its mean spin, the
    layer's mean projection F_h(A) = sum_j V_jk m_j(A) and the projection's conditional noise sum_j V_jk^2 (1 - m_j(A)^2) give a Gaussian kernel T_h(Bh | A);
    the visible layer the same given Bh. The stationary law of T_v T_h on the grid gives the chain's variance of A (chi_v,k) and of Bh (chi_h,k), their full
    and within-well forms (the well of Abar). The grid is widened until the stationary mass at its ends is negligible."""
    lam = float(S[k]); psi = gh * lam * V[:, k]; phi = gv * lam * U[:, k]
    sv_ = math.sqrt(max(float(chi_guess[0]), 0.3)); sh_ = math.sqrt(max(float(chi_guess[1]), 0.3))
    for attempt in range(4):
        Lv = span * sv_ * (1.5 ** attempt); Lh = span * sh_ * (1.5 ** attempt)
        A = Abar_v + np.linspace(-Lv, Lv, n_grid); Bg = Abar_h + np.linspace(-Lh, Lh, n_grid)
        ah = mu_h[None, :] + psi[None, :] * (A[:, None] - Abar_v)
        mh, _, rh_A = smoothed(ah, Vh_ex[None, :])
        Fh = mh @ V[:, k]; vNh = np.maximum(rh_A @ (V[:, k] ** 2), 1e-9)
        av = mu_v[None, :] + phi[None, :] * (Bg[:, None] - Abar_h)
        mv, _, rv_B = smoothed(av, Vv_ex[None, :])
        Fv = mv @ U[:, k]; vNv = np.maximum(rv_B @ (U[:, k] ** 2), 1e-9)
        Th = np.exp(-(Bg[:, None] - Fh[None, :]) ** 2 / (2.0 * vNh[None, :])); Th /= np.maximum(Th.sum(0, keepdims=True), 1e-300)     # (B | A)
        Tv = np.exp(-(A[:, None] - Fv[None, :]) ** 2 / (2.0 * vNv[None, :])); Tv /= np.maximum(Tv.sum(0, keepdims=True), 1e-300)      # (A' | B)
        p_v = stationary(Tv @ Th); p_h = Th @ p_v; p_h /= p_h.sum()
        edge = max(p_v[:3].sum(), p_v[-3:].sum(), p_h[:3].sum(), p_h[-3:].sum())
        if edge < 1e-6:
            break

    def moments(p, x, xbar):
        m1 = float(p @ x); m2 = float(p @ x ** 2); full = m2 - m1 ** 2
        # the well of xbar: the grid interval around the mode nearest xbar bounded by the nearest local minima of p (the within-well variance)
        i0 = int(np.argmin(np.abs(x - xbar))); pk = np.where((p[1:-1] >= p[:-2]) & (p[1:-1] >= p[2:]))[0] + 1
        i_mode = int(pk[np.argmin(np.abs(pk - i0))]) if pk.size else int(np.argmax(p))
        lo = i_mode
        while lo > 0 and p[lo - 1] <= p[lo]:
            lo -= 1
        hi = i_mode
        while hi < p.size - 1 and p[hi + 1] <= p[hi]:
            hi += 1
        pw = p[lo:hi + 1] / max(p[lo:hi + 1].sum(), 1e-300); xw = x[lo:hi + 1]
        w1 = float(pw @ xw); w2 = float(pw @ xw ** 2)
        return dict(chi=full, chi_well=w2 - w1 ** 2, mean=m1, mean_well=w1, well_mass=float(p[lo:hi + 1].sum()), n_modes=int(pk.size) if pk.size else 1)
    out = dict(k=int(k), lam=lam, v=moments(p_v, A, Abar_v), h=moments(p_h, Bg, Abar_h), slope_h_at_bar=float(np.gradient(Fh, A)[n_grid // 2]), slope_v_at_bar=float(np.gradient(Fv, Bg)[n_grid // 2]),
               noise_h_at_bar=float(vNh[n_grid // 2]), noise_v_at_bar=float(vNv[n_grid // 2]), edge_mass=float(edge), grid_half_width_v=float(Lv), grid_half_width_h=float(Lh))
    out["gain_lin"] = math.sqrt(max(out["slope_h_at_bar"] * out["slope_v_at_bar"], 0.0))
    return out


def chi_used(mom):
    """The chain's variance to carry: the full stationary variance, except when the law has a far secondary mode and the well of the ordered amplitude holds 90
    percent of the mass (the frozen pair's within-well variance; a critical pair's two shallow wells are one reading)."""
    return mom["chi_well"] if (mom["n_modes"] > 1 and mom["well_mass"] > 0.9) else mom["chi"]


def predict_row(W, gh, gv, a_pre, b_pre, shift_h, shift_v, mu_h0, mu_v0, variant="M", K=N_PAIRS, n_outer=40, damp=0.35, tol=1e-3, m_v_start=None, log_fn=None):
    """The joint fixed point of the K pair chains and the bulk at the ordered state. Variant M: the per-node mean arguments mu are the given (measured) ones;
    variant W: mu follows the mean-field fixed point mu_h = g_h (W^T mbar_v + b) + shift_h, mbar = erf(mu / sqrt(2 (1 + V))) from W alone (started at m_v_start,
    the data-row start of the chains). The per-node field variances: the linear response of the whole map at the state's smoothed slopes and noises
    (`BF.linear_response_full`, Part AO's coherent loop in per-node form) with the K tracked pairs' diagonal terms swapped from their linear values to their
    chains' variances; each chain sees the field variance of every other direction. Returns the per-pair chi (both layers, full and within-well), the
    per-node field variances, mu and mbar, and the convergence record."""
    n_v, n_h = W.shape
    U, S, Vt = np.linalg.svd(W, full_matrices=False); V = Vt.T; K = min(K, S.size); lam2 = S ** 2
    mu_h = np.array(mu_h0, float); mu_v = np.array(mu_v0, float)
    if variant == "W":
        mbar_v = np.array(m_v_start, float) if m_v_start is not None else erf(mu_v / math.sqrt(2.0))
    Vh = gh ** 2 * (W ** 2).sum(0); Vv = gv ** 2 * (W ** 2).sum(1)          # the quenched start
    chi_v = np.ones(K); chi_h = np.ones(K); hist = []
    for it in range(n_outer):
        mbh, slh, rh = smoothed(mu_h, Vh); mbv, slv, rv = smoothed(mu_v, Vv)
        if variant == "W":
            # the mean-field fixed point of (mbar_v, mbar_h) at the current field variances, iterated to convergence inside each outer step (the outer
            # damping applies to the variances and the chains only; an outer-damped mu iteration crawled for 40 steps on the (196, 784) rows)
            mu_h_old, mu_v_old = mu_h.copy(), mu_v.copy()
            for _ in range(400):
                mu_h_new = gh * (mbar_v @ W + b_pre) + shift_h
                mbh_new, _, _ = smoothed(mu_h_new, Vh)
                mu_v_new = gv * (mbh_new @ W.T + a_pre) + shift_v
                mbv_new, _, _ = smoothed(mu_v_new, Vv)
                step_ = float(np.abs(mbv_new - mbar_v).max())
                mbar_v = 0.5 * mbar_v + 0.5 * mbv_new
                if step_ < 1e-7:
                    break
            mu_h = gh * (mbar_v @ W + b_pre) + shift_h; mbh, slh, rh = smoothed(mu_h, Vh)
            mu_v = gv * (mbh @ W.T + a_pre) + shift_v; mbv, slv, rv = smoothed(mu_v, Vv)
            d_mu = float(max(np.abs(mu_h - mu_h_old).max(), np.abs(mu_v - mu_v_old).max()))
        else:
            d_mu = 0.0
        lr = BF.linear_response_full(W, gh, gv, slh, slv, rh, rv)
        chi_lin_v = np.einsum("ik,ij,jk->k", U[:, :K], lr["Cv"], U[:, :K]); chi_lin_h = np.einsum("jk,jl,lk->k", V[:, :K], lr["Ch"], V[:, :K])
        Vh_new = lr["var_h"] + gh ** 2 * (V[:, :K] ** 2 * (lam2[:K] * (chi_v - chi_lin_v))[None, :]).sum(1)
        Vv_new = lr["var_v"] + gv ** 2 * (U[:, :K] ** 2 * (lam2[:K] * (chi_h - chi_lin_h))[None, :]).sum(1)
        Vh = (1 - damp) * Vh + damp * np.maximum(Vh_new, 1e-9) if it > 0 else np.maximum(Vh_new, 1e-9)
        Vv = (1 - damp) * Vv + damp * np.maximum(Vv_new, 1e-9) if it > 0 else np.maximum(Vv_new, 1e-9)
        mbh, _, _ = smoothed(mu_h, Vh); mbv, _, _ = smoothed(mu_v, Vv)
        Abar_v = U[:, :K].T @ mbv; Abar_h = V[:, :K].T @ mbh
        chains = []; chi_v_new = np.empty(K); chi_h_new = np.empty(K)
        for k in range(K):
            Vh_ex = np.maximum(Vh - gh ** 2 * lam2[k] * V[:, k] ** 2 * chi_v[k], 0.0); Vv_ex = np.maximum(Vv - gv ** 2 * lam2[k] * U[:, k] ** 2 * chi_h[k], 0.0)
            pc = pair_chain(k, U, S, V, gh, gv, mu_h, mu_v, Vh_ex, Vv_ex, float(Abar_v[k]), float(Abar_h[k]), chi_guess=(max(chi_v[k], chi_lin_v[k]), max(chi_h[k], chi_lin_h[k])))
            chains.append(pc); chi_v_new[k] = chi_used(pc["v"]); chi_h_new[k] = chi_used(pc["h"])
        d_chi = float(max(np.abs(chi_v_new / np.maximum(chi_v, 1e-9) - 1).max(), np.abs(chi_h_new / np.maximum(chi_h, 1e-9) - 1).max()))
        chi_v = (1 - damp) * chi_v + damp * chi_v_new if it > 0 else chi_v_new
        chi_h = (1 - damp) * chi_h + damp * chi_h_new if it > 0 else chi_h_new
        hist.append(dict(it=it, d_chi=d_chi, d_mu=d_mu, chi_v=chi_v.tolist(), chi_h=chi_h.tolist(), var_h=float(Vh.mean()), var_v=float(Vv.mean()), rho_A=lr["rho_A"]))
        if log_fn:
            log_fn(f"  {variant} it {it} d_chi {d_chi:.3g} d_mu {d_mu:.3g} chi_v {np.round(chi_v, 2).tolist()} var_h {Vh.mean():.4f} var_v {Vv.mean():.4f}")
        if it > 1 and d_chi < tol and d_mu < 1e-3:
            break
    mbh, slh, rh = smoothed(mu_h, Vh); mbv, slv, rv = smoothed(mu_v, Vv)
    # the final pass at the converged state: the chains' own values, not the damped average
    Abar_v = U[:, :K].T @ mbv; Abar_h = V[:, :K].T @ mbh; chains = []
    for k in range(K):
        Vh_ex = np.maximum(Vh - gh ** 2 * lam2[k] * V[:, k] ** 2 * chi_v[k], 0.0); Vv_ex = np.maximum(Vv - gv ** 2 * lam2[k] * U[:, k] ** 2 * chi_h[k], 0.0)
        pc = pair_chain(k, U, S, V, gh, gv, mu_h, mu_v, Vh_ex, Vv_ex, float(Abar_v[k]), float(Abar_h[k]), chi_guess=(chi_v[k], chi_h[k]))
        chains.append(pc)
    chi_v = np.array([chi_used(c["v"]) for c in chains]); chi_h = np.array([chi_used(c["h"]) for c in chains])
    return dict(variant=variant, K=K, chi_v=chi_v.tolist(), chi_h=chi_h.tolist(), chi_lin_v=chi_lin_v.tolist(), chi_lin_h=chi_lin_h.tolist(), chains=chains,
                var_h_nodes=Vh, var_v_nodes=Vv, var_h=float(Vh.mean()), var_v=float(Vv.mean()), var_h_lin=float(lr["var_h"].mean()), var_v_lin=float(lr["var_v"].mean()),
                mu_h=mu_h, mu_v=mu_v, mbar_h=mbh, mbar_v=mbv, slope_h=slh, slope_v=slv, noise_h=rh, noise_v=rv, Abar_v=Abar_v.tolist(), Abar_h=Abar_h.tolist(),
                lam2_top=lam2[:K].tolist(), rho_A=lr["rho_A"], n_outer=len(hist), converged=bool(hist[-1]["d_chi"] < tol), hist=hist)


def gaussian_heat_mu(mu_h, mu_v, Vh, Vv, gh, gv, Q0):
    """The Gaussian-field heat per node with given per-node means and variances, over the bare Q0 (BF.gaussian_heat with mu arrays instead of a chain record)."""
    res = dict(ah=np.asarray(mu_h, float)[None, :], av=np.asarray(mu_v, float)[None, :])
    return BF.gaussian_heat(res, gh, gv, np.asarray(Vh, float)[None, :], np.asarray(Vv, float)[None, :], Q0)


def critical_term_A(W, U, V, S, gh, gv, qv, qh, chi_v, chi_h, K):
    """Part X's critical term (the basis-free scout's reader A) with the given pair variances in place of the recorded chi: the source-freezing baseline plus
    g^2 lambda_k^2 V_jk^2 (chi_k - c0_k) over the K pairs, c0_k the independent-spin value of the projection's variance."""
    W2 = W ** 2; lam2 = S ** 2
    c0_v = (U[:, :K] ** 2).T @ (1 - qv); c0_h = (V[:, :K] ** 2).T @ (1 - qh)
    sf_h = gh ** 2 * ((1 - qv) @ W2); sf_v = gv ** 2 * ((1 - qh) @ W2.T)
    crit_h = (gh[:, None] ** 2 * V[:, :K] ** 2 * (lam2[:K] * np.maximum(np.asarray(chi_v)[:K] - c0_v, 0.0))[None, :]).sum(1)
    crit_v = (gv[:, None] ** 2 * U[:, :K] ** 2 * (lam2[:K] * np.maximum(np.asarray(chi_h)[:K] - c0_h, 0.0))[None, :]).sum(1)
    return dict(var_h_nodes=sf_h + crit_h, var_v_nodes=sf_v + crit_v, sf_h=float(sf_h.mean()), sf_v=float(sf_v.mean()), crit_h=float(crit_h.mean()), crit_v=float(crit_v.mean()), c0_v=c0_v.tolist(), c0_h=c0_h.tolist())


def part1_row(rid, chains=128, sweeps=300, K=N_PAIRS, variants=("M", "W")):
    """One centered row's end state: the node chain rerun with the basis-free scout's seeds (the identity against its record), then the joint fixed point of the
    pair chains in both variants, the comparisons with the measured within-chain pair variances, the per-node field variances and the heat."""
    t0 = time.time()
    st = BF.end_state(rid); cfg = st["cfg"]; n_v, n_h = cfg["n_v"], cfg["nh"]; W = st["W"]
    m = BF.model_at(cfg, W, st["a"], st["b"]); ch = Q.chain_of(m)
    gh = ch.gain_h().numpy(); gv = ch.gain_v().numpy()
    U, S, Vt = np.linalg.svd(W, full_matrices=False); V = Vt.T; K = min(K, S.size)
    D_ = C.get_data(cfg["dataset"]); X = torch.tensor(D_["spins"], dtype=torch.float64)
    rng = np.random.default_rng(10_000 + cfg["seed"]); idx = rng.choice(X.shape[0], chains, replace=True); v0 = X[idx]
    burn = sweeps // 4
    res = ML2.node_chain(ch, v0, sweeps, torch.Generator().manual_seed(777 + cfg["seed"]), burn)
    summ = ML2.node_summary(res, ch, U=U, V=V)
    bf = jload(BFROOT / "part2" / f"{rid}.json") if (BFROOT / "part2" / f"{rid}.json").exists() else None
    meas = dict(var_h=summ["var_h_mean"], var_v=summ["var_v_mean"], V0_h=summ["V0_h_mean"], V0_v=summ["V0_v_mean"], Q_over_Q0=summ["Q_over_Q0"], Q0=summ["Q0"], Q_meas_form_over_Q0=summ["Q_meas_form_over_Q0"],
                q_v=float((res["v"] ** 2).mean()), q_h=float((res["h"] ** 2).mean()), identity_var_h_vs_bf=(summ["var_h_mean"] - bf["measured"]["var_h"]) if bf else None,
                identity_var_v_vs_bf=(summ["var_v_mean"] - bf["measured"]["var_v"]) if bf else None, identity_Q_vs_bf=(summ["Q_over_Q0"] - bf["measured"]["Q_over_Q0"]) if bf else None)
    chi_meas_v = np.array(bf["exact"]["chi_within_v_top"]) if bf else None; chi_meas_h = np.array(bf["exact"]["chi_within_h_top"]) if bf else None
    rec_chiabs_v = np.array(bf["predA"]["rec_chiabs_v"]) if bf else None; rec_chiabs_h = np.array(bf["predA"]["rec_chiabs_h"]) if bf else None
    mu_h_meas = res["ah"].mean(0); mu_v_meas = res["av"].mean(0)
    var_h_meas_node = np.maximum(res["ah2"] - res["ah"] ** 2, 0.0).mean(0); var_v_meas_node = np.maximum(res["av2"] - res["av"] ** 2, 0.0).mean(0)
    mbar_h_meas = res["h"].mean(0); mbar_v_meas = res["v"].mean(0)
    qv = (res["v"] ** 2).mean(0); qh = (res["h"] ** 2).mean(0)
    a_pre = (ch.a + ch.field_v).numpy(); b_pre = (ch.b + ch.field_h).numpy(); sh_ = ch.shift_h.numpy(); sv_ = ch.shift_v.numpy()
    logf = lambda s: plog(rid, s)
    out = dict(id=rid, n_v=n_v, nh=n_h, seed=cfg["seed"], dataset=cfg["dataset"], K=K, chains=chains, sweeps=sweeps, measured=meas, lam2_top=(S[:K] ** 2).tolist(),
               weff_top=(bf["exact"]["weff_top"] if bf else None), chi_meas_within_v=(chi_meas_v.tolist() if bf else None), chi_meas_within_h=(chi_meas_h.tolist() if bf else None),
               rec_chiabs_v=(rec_chiabs_v.tolist() if bf else None), rec_chiabs_h=(rec_chiabs_h.tolist() if bf else None), chi_lr_bf_v=(bf["predB"]["chi_lr_v_top"] if bf else None),
               bf_predA_var_over_V0=((bf["predA"]["var_over_V0_h"], bf["predA"]["var_over_V0_v"]) if bf else None), bf_predB_var_over_V0=((bf["predB"]["var_over_V0_h"], bf["predB"]["var_over_V0_v"]) if bf else None),
               bf_heat=(bf["heat"] if bf else None), between_chain_sd_mbar_h=float(res["h"].std(0).mean()), between_chain_sd_mbar_v=float(res["v"].std(0).mean()), variants={})
    m_v_start = X[idx].numpy().mean(0)
    for var in variants:
        tv = time.time(); logf(f"{rid} variant {var}")
        pr = predict_row(W, gh, gv, a_pre, b_pre, sh_, sv_, mu_h_meas, mu_v_meas, variant=var, K=K, m_v_start=m_v_start, log_fn=logf)
        A = critical_term_A(W, U, V, S, gh, gv, qv, qh, pr["chi_v"], pr["chi_h"], K)
        mu_h_use = pr["mu_h"] if var == "W" else mu_h_meas; mu_v_use = pr["mu_v"] if var == "W" else mu_v_meas
        Q0 = summ["Q0"]
        lr_end = BF.linear_response_full(W, gh, gv, pr["slope_h"], pr["slope_v"], pr["noise_h"], pr["noise_v"])
        heat = dict(measured=summ["Q_over_Q0"], meas_var_form=summ["Q_meas_form_over_Q0"],
                    fixed_point=(gaussian_heat_mu(mu_h_use, mu_v_use, pr["var_h_nodes"], pr["var_v_nodes"], gh, gv, Q0)),
                    fixed_point_mu_meas=(BF.gaussian_heat(res, gh, gv, pr["var_h_nodes"], pr["var_v_nodes"], Q0)),
                    critical_A=(BF.gaussian_heat(res, gh, gv, A["var_h_nodes"], A["var_v_nodes"], Q0)),
                    linear=(BF.gaussian_heat(res, gh, gv, lr_end["var_h"], lr_end["var_v"], Q0)))
        chi_v = np.array(pr["chi_v"]); chi_h = np.array(pr["chi_h"])
        comp = {}
        if bf:
            comp = dict(ratio_v=(chi_v / chi_meas_v[:K]).tolist(), ratio_h=(chi_h / chi_meas_h[:K]).tolist(), ratio_lin_v=(np.array(pr["chi_lin_v"]) / chi_meas_v[:K]).tolist(), ratio_lin_h=(np.array(pr["chi_lin_h"]) / chi_meas_h[:K]).tolist(),
                        ratio_v_rec=(chi_v / rec_chiabs_v[:K]).tolist(), ratio_h_rec=(chi_h / rec_chiabs_h[:K]).tolist())
            sel_v = chi_meas_v[:K] > 2.0; sel_h = chi_meas_h[:K] > 2.0
            comp.update(n_pairs_above2_v=int(sel_v.sum()), n_pairs_above2_h=int(sel_h.sum()),
                        n_within20_v=int((np.abs(chi_v / chi_meas_v[:K] - 1) <= 0.2)[sel_v].sum()), n_within20_h=int((np.abs(chi_h / chi_meas_h[:K] - 1) <= 0.2)[sel_h].sum()),
                        n_lin_within20_v=int((np.abs(np.array(pr["chi_lin_v"]) / chi_meas_v[:K] - 1) <= 0.2)[sel_v].sum()), n_lin_within20_h=int((np.abs(np.array(pr["chi_lin_h"]) / chi_meas_h[:K] - 1) <= 0.2)[sel_h].sum()))
        out["variants"][var] = dict(chi_v=pr["chi_v"], chi_h=pr["chi_h"], chi_lin_v=pr["chi_lin_v"], chi_lin_h=pr["chi_lin_h"], chi_v_full=[c["v"]["chi"] for c in pr["chains"]], chi_h_full=[c["h"]["chi"] for c in pr["chains"]],
                                    gain_lin_chain=[c["gain_lin"] for c in pr["chains"]], well_mass_v=[c["v"]["well_mass"] for c in pr["chains"]], n_modes_v=[c["v"]["n_modes"] for c in pr["chains"]], edge_mass=[c["edge_mass"] for c in pr["chains"]],
                                    var_h=pr["var_h"], var_v=pr["var_v"], var_over_V0_h=pr["var_h"] / summ["V0_h_mean"], var_over_V0_v=pr["var_v"] / summ["V0_v_mean"],
                                    ratio_var_h=pr["var_h"] / summ["var_h_mean"], ratio_var_v=pr["var_v"] / summ["var_v_mean"], var_h_lin=pr["var_h_lin"], var_v_lin=pr["var_v_lin"],
                                    critA_var_h=float(A["var_h_nodes"].mean()), critA_var_v=float(A["var_v_nodes"].mean()), critA_ratio_h=float(A["var_h_nodes"].mean() / summ["var_h_mean"]), critA_ratio_v=float(A["var_v_nodes"].mean() / summ["var_v_mean"]),
                                    critA_parts=dict(sf_h=A["sf_h"], sf_v=A["sf_v"], crit_h=A["crit_h"], crit_v=A["crit_v"]), heat=heat, comparison=comp, Abar_v=pr["Abar_v"], Abar_h=pr["Abar_h"],
                                    n_outer=pr["n_outer"], converged=pr["converged"], rho_A=pr["rho_A"], hist=pr["hist"], seconds=time.time() - tv,
                                    mbar_rms_diff_h=float(np.sqrt(np.mean((pr["mbar_h"] - mbar_h_meas) ** 2))), mbar_rms_diff_v=float(np.sqrt(np.mean((pr["mbar_v"] - mbar_v_meas) ** 2))),
                                    mu_rms_diff_h=float(np.sqrt(np.mean((pr["mu_h"] - mu_h_meas) ** 2))), mu_rms_diff_v=float(np.sqrt(np.mean((pr["mu_v"] - mu_v_meas) ** 2))),
                                    q_v_pred=float((pr["mbar_v"] ** 2).mean()), q_h_pred=float((pr["mbar_h"] ** 2).mean()), q_v_meas=meas["q_v"], q_h_meas=meas["q_h"],
                                    var_node_rms_rel_h=float(np.sqrt(np.mean((pr["var_h_nodes"] / np.maximum(var_h_meas_node, 1e-9) - 1) ** 2))), var_node_rms_rel_v=float(np.sqrt(np.mean((pr["var_v_nodes"] / np.maximum(var_v_meas_node, 1e-9) - 1) ** 2))))
        (ROOT / "part1").mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ROOT / "part1" / f"{rid}_{var}.npz", var_h_nodes=pr["var_h_nodes"], var_v_nodes=pr["var_v_nodes"], mu_h=pr["mu_h"], mu_v=pr["mu_v"], mbar_h=pr["mbar_h"], mbar_v=pr["mbar_v"],
                            var_h_meas_node=var_h_meas_node, var_v_meas_node=var_v_meas_node, mu_h_meas=mu_h_meas, mu_v_meas=mu_v_meas, mbar_h_meas=mbar_h_meas, mbar_v_meas=mbar_v_meas,
                            critA_var_h=A["var_h_nodes"], critA_var_v=A["var_v_nodes"])
        vv = out["variants"][var]
        print(rid, var, "chi_v pred", np.round(chi_v, 2).tolist(), "meas", (np.round(chi_meas_v[:K], 2).tolist() if bf else None), "var/V0 h,v", f"{vv['var_over_V0_h']:.3f} {vv['var_over_V0_v']:.3f}",
              "meas", f"{meas['var_h'] / meas['V0_h']:.3f} {meas['var_v'] / meas['V0_v']:.3f}", "heat meas/fp/A/lin", f"{heat['measured']:.3f} {heat['fixed_point']:.3f} {heat['critical_A']:.3f} {heat['linear']:.3f}",
              f"conv {pr['converged']} {pr['n_outer']} it {vv['seconds']:.0f}s", flush=True)
    out["seconds"] = time.time() - t0
    prev = ROOT / "part1" / f"{rid}.json"
    if prev.exists():
        old_rec = jload(prev)
        for var, rec in old_rec.get("variants", {}).items():
            if var not in out["variants"]:
                out["variants"][var] = rec
        out["variant_runs"] = dict(old_rec.get("variant_runs", {}), **{var: utcnow() for var in variants})
    else:
        out["variant_runs"] = {var: utcnow() for var in variants}
    jdump(out, ROOT / "part1" / f"{rid}.json")
    return out


def claim(key):
    """A mkdir claim under this task's ROOT/claims (two lanes, cores 22 and 23): the first lane to create the directory runs the item."""
    (ROOT / "claims").mkdir(parents=True, exist_ok=True)
    try:
        (ROOT / "claims" / key).mkdir()
        return True
    except FileExistsError:
        return False


def plog(rid, msg):
    (ROOT / "part1").mkdir(parents=True, exist_ok=True)
    line = f"[{utcnow()}] {msg}"
    print(line, flush=True)
    with open(ROOT / "part1" / f"{rid}.log", "a") as f:
        f.write(line + "\n")


def part1_rows():
    d = jload(ROOT / "declared.json") if (ROOT / "declared.json").exists() else {}
    return d.get("part1", {}).get("rows") or ["mnist7c_paper_nh196_s0", "mnist7c_paper_nh196_s1", "mnist7c_paper_nh196_s2", "mnist14c_paper_nh196_s0", "mnist14c_paper_nh196_s1", "mnist14c_paper_nh196_s2",
                                               "mnist14c_paper_nh784_s0", "mnist14c_paper_nh784_s1", "mnist14c_paper_nh784_s2"]


def cmd_part1(a):
    for rid in (a.ids or part1_rows()):
        if (ROOT / "part1" / f"{rid}.json").exists() and not a.fresh:
            print("exists", rid); continue
        if not claim(f"part1_{rid}" + ("" if tuple(a.variants) == ("M", "W") else "_" + "".join(a.variants) + str(a.pass_id))):
            print("claimed", rid); continue
        part1_row(rid, variants=tuple(a.variants))


# ---------------------------------------------------------------------------------------------------------------------
# declarations, coordination, status
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists", p); return
    d = jload(Path(a.file)); d["declared_at"] = utcnow()
    jdump(d, p); print("declared", p, d["declared_at"])


def cmd_amend(a):
    d = jload(ROOT / "declared.json")
    note = dict(at=utcnow(), note=a.note, applies_to=a.applies_to)
    if a.file:
        note["content"] = jload(Path(a.file))
        for k, v in note["content"].items():
            d[k] = v
    d.setdefault("amendments", []).append(note)
    jdump(d, ROOT / "declared.json"); print("amended", len(d["amendments"]), note["at"])


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_mnist_law_3_agent",
             task="clln-edges E4 (task clln-e4-rkm-mnist-law-3): the end-state heat from W alone and a second ordered direction on MNIST; CPU only, two single-thread torch lanes on logical cores 22 and 23, no GPU process",
             proc_pattern="e4_rkm_mnist_law_3.py", updated=utcnow(), using=dict(cpu_cores=a.cores, gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - a.cores, gpu_procs=8, note="the standing direction (2026-10-28): the RKM experiments outrank every other job; this task holds cores 22 and 23 (coordinator's brief); nothing on 9-11, 25-27 (the 28x28 replica), 17, 18 (effort 2), 0, 2-8, 12-14, 24, 28, 29 (the sibling RKM scouts)"),
             requests_to_peer=[], marginal_utility="moderate: effort 4's RKM heat law on real data (the end-state prediction from W alone, the two-mode test); rows costed in results/e4_rkm_mnist_law_3/bench.json")
    jdump(d, COORD); print("coord", COORD)


def finished_rows():
    return ML.finished_rows(ROOT)


def cmd_status(a):
    done = finished_rows(); live = [p.parent.name for p in (ROOT / "runs").glob("*/log.txt") if "done" not in open(p).read()]
    print(f"done {len(done)} {[d.name for d in done]} live {len(live)} {live}")
    for d in done + [ROOT / "runs" / l for l in live]:
        lines = [l for l in open(d / "log.txt").read().splitlines() if "step" in l]
        if lines:
            print(" ", d.name, lines[-1][:220])
        M, _ = C.load_run(d) if (d / "metrics.csv").exists() else (None, None)
        if M is not None and "n_modes_cvh" in M:
            fin = np.isfinite(M["n_modes_cvh"])
            print("   count", M["n_modes_cvh"][fin][-6:].astype(int).tolist(), "cvh_sv2", np.round(M["cvh_sv2"][fin][-6:], 3).tolist(), "e_tot", np.round(M["e_tot"][fin][-3:], 3).tolist())
    p1 = sorted((ROOT / "part1").glob("*.json")) if (ROOT / "part1").exists() else []
    print("part1 done", len(p1), [p.stem for p in p1])


def main(argv=None):
    torch.set_num_threads(1)
    install()
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data")
    p = sub.add_parser("bench"); p.add_argument("--shapes", nargs="+", default=["m7_h196"]); p.add_argument("--arms", nargs="+", default=["paper_mf"]); p.add_argument("--steps", type=int, default=200)
    p = sub.add_parser("declare"); p.add_argument("--file", required=True); p.add_argument("--force", action="store_true")
    p = sub.add_parser("amend"); p.add_argument("--note", required=True); p.add_argument("--applies-to", default=""); p.add_argument("--file", default=None)
    p = sub.add_parser("run"); p.add_argument("--shape", required=True); p.add_argument("--arm", default="paper"); p.add_argument("--seed", type=int, default=0); p.add_argument("--steps", type=int, default=None)
    p.add_argument("--tag", default=""); p.add_argument("--protocol", default=""); p.add_argument("--fresh", action="store_true")
    p = sub.add_parser("part1"); p.add_argument("--ids", nargs="*", default=None); p.add_argument("--fresh", action="store_true"); p.add_argument("--variants", nargs="+", default=["M", "W"]); p.add_argument("--pass-id", default="")
    sub.add_parser("rows"); sub.add_parser("status")
    p = sub.add_parser("coord"); p.add_argument("--cores", type=int, default=2)
    sub.add_parser("analyze"); sub.add_parser("figures")
    a = ap.parse_args(argv)
    if a.cmd in ("analyze", "figures"):
        from experiments import e4_rkm_mnist_law_3_analysis as AN
        return (AN.cmd_analyze if a.cmd == "analyze" else AN.cmd_figures)(a)
    return {"data": cmd_data, "bench": cmd_bench, "declare": cmd_declare, "amend": cmd_amend, "run": cmd_run, "rows": cmd_rows, "coord": cmd_coord, "status": cmd_status, "part1": cmd_part1}[a.cmd](a)


if __name__ == "__main__":
    main()
