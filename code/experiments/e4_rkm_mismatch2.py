"""Task clln-e4-rkm-mismatch2: the two rows the comparator-mismatch scout (docs/E4_PHASE.md Part T, results/e4_rkm_disorder/) named next.
The smallest extension of that scout's driver experiments/e4_rkm_disorder.py, whose machinery (and the off-diagonal, Bachtis and collapse
scouts' under it) this module installs under its own root.

Part 1, the connected reading. The landed Part B rows store at every chi checkpoint the moments of the magnetization m = u1 . s / N_v over
the chi chain (128 chains x 300 sweeps, the first quarter burnt): chi = N_v var(m) over the pooled samples, chiabs = N_v (<m^2> - <|m|>^2),
mmean = <m>, mabs, m2, m4, the Binder ratio. The per-spin chain means and the samples were not stored, so the brief's residual (the spins
with the pinned comparators' static pattern subtracted before the projection on u1) is read in two steps:
  (a) the landed metrics, every row and size: the variance of a residual m - c with c any constant pattern's projection IS chi (var is
      shift-free), so the raw chi already reads the connected fluctuation with the static pattern removed; what the stored moments add is
      the split of the peak into the connected within-well part and the sign-hopping part (chi - chiabs), the static <m> and the Binder;
  (b) REPLAYS of the N 500 and N 1000 rows (sigma_q 0, 0.1, 0.25; both arms; the three realizations; the Bachtis controls) that reproduce
      the landed rows bit for bit (the same streams; `identity.json` checks every shared column to the digit) and record, from the same
      chain samples, the quantities the moments cannot give: the pinned fraction (|<s_i>| above 0.9 over the chain), the residual's
      Binder ratio and chiabs with the pinned pattern subtracted (`*_res`), the fully centered (pooled) Binder, the WITHIN-chain chi
      (no hopping, no between-chain term) and the FREE-subset chi (the unpinned spins along u1 restricted and renormalized: the critical
      fluctuation of the spins that can still fluctuate), pooled and within; the hidden layer's pinned fraction and within chi along v1.
Part 2, the bias-range arm. `wide_q<s>`: the paper arm with the bias clip raised from 8e-3 S to BIAS_CLIP (W's clip unchanged;
`TwinRKM.apply(b_max=)`); `fast<K>_q<s>`: the same with the bias rate multiplied by K (the landed rows' biases never reach 6e-4 S in
2000 updates at the paper's rate, so the clip alone cannot act inside the window; K is chosen by the declared probe). `clipcheck` is the
one-row check that the raised clip can shift a comparator's threshold by at least 2 sigma_t.

Commands (results under results/e4_rkm_mismatch2/):
  data | clipcheck | declare | amend | probe | pilot --shape S --arm A | schedule | run --shape S --arm A --seed k --tag ft |
  replay --src-root disorder|bachtis --src RUNID | queue | analyze | figures | coord | status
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
from experiments import e4_rkm_disorder as D  # noqa: E402
from experiments import e4_rkm_offdiag as O  # noqa: E402

EXP = "e4_rkm_mismatch2"
ROOT = results_dir(EXP)
DISORDER_ROOT = results_dir("e4_rkm_disorder")
BACHTIS_ROOT = results_dir("e4_rkm_bachtis")
COORD = Path("coord/clln_edges_rkm_mismatch2_agent.json")
K_MODES = base.K_MODES
utcnow, jdump, jload, log, qtag = base.utcnow, base.jdump, base.jload, base.log, D.qtag

BIAS_CLIP = 0.5                 # S, the raised bias clip (W's clip stays 8e-3 S); the arithmetic in cmd_declare and cmd_clipcheck
K_PROBE = (30, 100, 300)        # the bias-rate multipliers the probe tries
PART2_Q = (0.0, 0.1, 0.25)
PART2_SIZES = ("d500", "d1000")
PART1_Q = (0.1, 0.25)
PINNED = 0.9                    # |<s_i>| over the chain above which a spin counts as pinned

NEW_ARMS = {}
for _q in PART2_Q:
    NEW_ARMS[f"wide_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, bias_clip=BIAS_CLIP, bias_rate_mult=1.0)
    for _K in K_PROBE:
        NEW_ARMS[f"fast{_K}_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, bias_clip=BIAS_CLIP, bias_rate_mult=float(_K))

# amendment 1: the offsets on ONE layer's comparators only (the other layer's zeroed after the same draw): hidden only at the paper's rate and
# clip (hid_q<s>), hidden only and visible only at the chosen K and the raised clip (fast<K>h_q<s>, fast<K>v_q<s>)
for _q in (0.1,):
    NEW_ARMS[f"hid_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, offset_layer="h")
    NEW_ARMS[f"vis_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, offset_layer="v")     # amendment 3
    for _K in K_PROBE:
        NEW_ARMS[f"fast{_K}h_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, bias_clip=BIAS_CLIP, bias_rate_mult=float(_K), offset_layer="h")
        NEW_ARMS[f"fast{_K}v_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, bias_clip=BIAS_CLIP, bias_rate_mult=float(_K), offset_layer="v")

# amendment 2: the TRIM arm: the biases set at the init to cancel every comparator's offset exactly at the init conductance sums
# (b_j = t_q M_j / (v0/2 - |t_q|), the hardware's one-time bias trim), then the paper's rate (K 1) with the raised clip (a trim of a
# 0.25 sigma_t offset needs 0.02 S at N 1000, above the paper's clip)
for _q in (0.1, 0.25):
    NEW_ARMS[f"trim_{qtag(_q)}"] = dict(model="rkm", law="linear", form="binarized", rule="local", sigma_q=_q, freeze_bias=False, bias_clip=BIAS_CLIP, bias_rate_mult=1.0, trim=True)

_ORIG = {}


def install():
    """Install the disorder driver's machinery (and the scouts' under it), move the roots and the coordination file to this task's, add the
    arms and put this task's Run in the disorder driver's place (its pilot, run, schedule and bench commands build `D.Run`)."""
    if _ORIG:
        return
    D.install()
    _ORIG.update(D_ROOT=D.ROOT, B_ROOT=B.ROOT, C_ROOT=C.ROOT, C_COORD=C.COORD, D_COORD=D.COORD, ARMS=dict(C.ARMS), D_Run=D.Run)
    D.ROOT = ROOT; B.ROOT = ROOT; C.ROOT = ROOT; C.COORD = COORD; D.COORD = COORD
    C.ARMS.update(NEW_ARMS); D.Run = Run


def restore():
    if not _ORIG:
        return
    D.ROOT = _ORIG["D_ROOT"]; B.ROOT = _ORIG["B_ROOT"]; C.ROOT = _ORIG["C_ROOT"]; C.COORD = _ORIG["C_COORD"]; D.COORD = _ORIG["D_COORD"]; D.Run = _ORIG["D_Run"]
    for k in list(C.ARMS):
        if k not in _ORIG["ARMS"]:
            del C.ARMS[k]
    _ORIG.clear()
    D.restore()


# ---------------------------------------------------------------------------------------------------------------------
# the run: the disorder scout's with the bias clip and rate, and the chain-sample reading at every chi checkpoint
# ---------------------------------------------------------------------------------------------------------------------
EXTRA_KEYS = ("chi_pool", "chi_within", "chi_free", "chi_free_within", "n_free", "u1_free_norm2", "pinned_v_frac", "pinned_h_frac_chain", "cp_u1", "binder_res", "chiabs_res",
              "mabs_res", "binder_c", "chih_within", "mmean_chainsd")


class Run(D.Run):
    """The disorder scout's row with: the bias clip `bias_clip` and the bias-rate multiplier `bias_rate_mult` from the arm's spec (defaults
    8e-3 S and 1: the paper's update bit for bit), and the chain-sample quantities of the module docstring recorded at every chi
    checkpoint (from the same chain, no extra random draw: a replay keeps the landed row's stream)."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.bias_clip = float(self.spec.get("bias_clip", 8e-3)); self.bias_mult = float(self.spec.get("bias_rate_mult", 1.0))
        self.offset_layer = self.spec.get("offset_layer", "both")
        if self.offsets is not None and self.offset_layer in ("h", "v"):
            m = self.model
            if self.offset_layer == "h":
                m.t_q_v = torch.zeros_like(m.t_q_v)
            else:
                m.t_q_h = torch.zeros_like(m.t_q_h)
            self.offsets["t_q_h"] = m.t_q_h; self.offsets["t_q_v"] = m.t_q_v
            self.config.update(offsets_rms_h_V=float(m.t_q_h.std()), offsets_rms_v_V=float(m.t_q_v.std()))
            np.savez(self.dir / "offsets.npz", t_q_h=m.t_q_h.cpu().numpy(), t_q_v=m.t_q_v.cpu().numpy())
        self.trim = bool(self.spec.get("trim", False))
        if self.trim and self.offsets is not None:
            m = self.model
            Mh = m.W.abs().sum(0) + m.cfg.g_leak; Mv = m.W.abs().sum(1) + m.cfg.g_leak
            m.b = (m.t_q_h * Mh / (m.half - m.t_q_h.abs())).clamp(-self.bias_clip, self.bias_clip)
            m.a = (m.t_q_v * Mv / (m.half - m.t_q_v.abs())).clamp(-self.bias_clip, self.bias_clip)
            self.config.update(trim_b_absmax_S=float(m.b.abs().max()), trim_a_absmax_S=float(m.a.abs().max()), trim_b_rms_S=float(m.b.std()))
        self.config.update(bias_clip=self.bias_clip, bias_rate_mult=self.bias_mult, offset_layer=self.offset_layer, trim=self.trim); jdump(self.config, self.dir / "config.json")
        self._extra = None

    def absorption(self):
        """The disorder scout's absorption measure with the two layers read independently (a layer whose offsets are all zero is skipped,
        the other still read; identical to the scout's on rows with offsets on both layers)."""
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
            out["pinned_h_frac"] = float((m.t_q_h.abs() > zh.abs() + 2 * m.sigma_t(m.cfg.n_v)).float().mean())
        if m.t_q_v is not None and float(m.t_q_v.abs().max()) > 0:
            out["absorb_v_total"], out["absorb_v_corr"] = slope(zv - zv0, m.t_q_v); out["absorb_v_bias"], _ = slope(bias_v, m.t_q_v)
        out["bias_h_rms_V"] = float(bias_h.std()); out["bias_v_rms_V"] = float(bias_v.std())
        out["b_absmax_S"] = float(m.b.abs().max()); out["a_absmax_S"] = float(m.a.abs().max())
        return out

    def update(self):
        m = self.model
        if self.is_rbm or self.is_probit:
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
            if self.bias_mult != 1.0:
                da = da * self.bias_mult; db = db * self.bias_mult
        m.apply(dW, da, db, b_max=self.bias_clip)

    def chi_and_tau(self, U, k, V=None):
        """The Bachtis chain (identical draws) with the samples kept for the chain-sample reading (`chain_reading`)."""
        m = self.model; S = self.setting; Bc = S["chi_chains"]; n = S["chi_sweeps"]
        gen = torch.Generator(device=self.device).manual_seed(777 + self.seed)
        idx = self.rng.choice(self.X.shape[0], Bc, replace=True); x = self.X[idx].clone()
        Uk = torch.tensor(U[:, :k], device=self.device, dtype=self.X.dtype)
        Vk = torch.tensor(V[:, :k], device=self.device, dtype=self.X.dtype) if V is not None else None
        ms = []; mh = []; xs = []; ys = []; burn = n // 4
        for t in range(n):
            x, y = m.gibbs(x, 1, gen)
            ms.append(((x / self.half) @ Uk / self.n_v))
            if Vk is not None:
                mh.append(((y / self.half) @ Vk / self.nh))
            if t >= burn:
                xs.append((x / self.half).to(torch.float32)); ys.append((y / self.half).to(torch.float32))
        M = torch.stack(ms).cpu().numpy()
        out = self._moments(M, burn, k, self.n_v)
        if Vk is not None:
            Mh = torch.stack(mh).cpu().numpy()
            out["hidden"] = self._moments(Mh, burn, k, self.nh)
        self._extra = chain_reading(M[burn:, :, 0], torch.stack(xs), U[:, 0], Mh[burn:, :, 0] if Vk is not None else None, torch.stack(ys) if Vk is not None else None,
                                    V[:, 0] if V is not None else None)
        return out

    def checkpoint(self, step):
        row = super().checkpoint(step)
        if self._extra is not None and "chi_u1" in row:
            for key, val in self._extra.items():
                row[key] = val
            self._extra = None
        return row


def chain_reading(m, X, u1, mh=None, Y=None, v1=None, pinned=PINNED):
    """The chain-sample quantities along u1 from the post-burn samples: m (T, B) the magnetization u1 . s / N_v per sweep and chain, X (T, B, N_v)
    the spins (+-1, float32), u1 (N_v,) unit. Every chi here is in the paramagnet-1 normalization, chi = var(u . s) for a unit u (= N_v x the
    stored chi_u1, the readers' convention). pooled = over every sample (chains and sweeps together, the Bachtis chi); within = inside each
    chain, averaged over chains; the pinned set = spins whose pooled mean exceeds `pinned` in magnitude; the residual p_res = p - c_p with
    p = u1 . s and c_p the pinned pattern's projection (the brief's residual: its variance is chi's, its Binder and chiabs are not); the
    free subset = the unpinned spins along u1 restricted and renormalized (chi_free = var(u_free . s_free), u_free = u1 on the free spins
    over its norm: the critical fluctuation of the spins that can still fluctuate)."""
    T, Bc = m.shape; N = X.shape[-1]
    p = m * N                                   # u1 . s per sample
    pp = p.reshape(-1)
    chi_pool = float(pp.var())
    chi_within = float(p.var(0).mean())
    sbar = X.reshape(-1, N).mean(0).double().numpy()
    mask = np.abs(sbar) > pinned; n_pin = int(mask.sum()); n_free = N - n_pin
    cp = float(u1[mask] @ sbar[mask]) if n_pin else 0.0
    pres = pp - cp
    m2r = float((pres ** 2).mean()); binder_res = float((pres ** 4).mean() / max(m2r * m2r, 1e-30)); mabs_res = float(np.abs(pres).mean())
    chiabs_res = m2r - mabs_res * mabs_res
    mc = pp - pp.mean(); v = float((mc ** 2).mean()); binder_c = float((mc ** 4).mean() / max(v * v, 1e-30))
    out = dict(chi_pool=chi_pool, chi_within=chi_within, pinned_v_frac=n_pin / N, cp_u1=cp, binder_res=binder_res, chiabs_res=float(chiabs_res), mabs_res=mabs_res, binder_c=binder_c,
               mmean_chainsd=float(p.mean(0).std()), n_free=n_free)
    uf = u1 * (~mask); n2 = float(uf @ uf)
    out["u1_free_norm2"] = n2
    if n_free > 0 and n2 > 1e-12:
        w = torch.tensor(uf / math.sqrt(n2), dtype=torch.float32)
        pu = (X @ w).double().numpy()           # (T, B): u_free . s_free
        out["chi_free"] = float(pu.reshape(-1).var()); out["chi_free_within"] = float(pu.var(0).mean())
    else:
        out["chi_free"] = float("nan"); out["chi_free_within"] = float("nan")
    if mh is not None and Y is not None:
        Nh = Y.shape[-1]
        out["chih_within"] = float((mh * Nh).var(0).mean())
        ybar = Y.reshape(-1, Nh).mean(0).double().numpy(); out["pinned_h_frac_chain"] = float((np.abs(ybar) > pinned).mean())
    else:
        out["chih_within"] = float("nan"); out["pinned_h_frac_chain"] = float("nan")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the clip check and the probe
# ---------------------------------------------------------------------------------------------------------------------
def clip_shift(n_v, nh, b_max, seed=0, W=None):
    """The threshold shift a bias at the clip gives a hidden comparator, (v0/2) b / (M + b) with M = sum_i |w_ij| + |b| + g_leak, in volts and in
    sigma_t, at the init W (seed) or at a given W (a landed endpoint)."""
    S = dict(C.SETTING)
    m = C.make_rkm(n_v, nh, seed, "cpu", S)
    if W is not None:
        m.W = torch.tensor(W, dtype=m.dtype)
    M0 = m.W.abs().sum(0) + m.cfg.g_leak
    shift = m.half * b_max / (M0 + b_max)
    sig = m.sigma_t(n_v)
    return dict(n_v=n_v, nh=nh, b_max_S=b_max, M_h_mean_S=float(M0.mean()), sigma_t_V=sig, shift_mean_V=float(shift.mean()), shift_min_V=float(shift.min()),
                shift_mean_sigma_t=float(shift.mean() / sig), shift_min_sigma_t=float(shift.min() / sig),
                b_for_2sigma_t_S=float((2 * sig * M0 / (m.half - 2 * sig)).mean()), b_for_1sigma_t_S=float((sig * M0 / (m.half - sig)).mean()))


def cmd_clipcheck(a):
    out = dict(bias_clip_S=BIAS_CLIP, old_clip_S=8e-3, rows=[])
    for n in (500, 1000):
        out["rows"].append(dict(where="init", **clip_shift(n, n, BIAS_CLIP)))
        out["rows"].append(dict(where="init_old_clip", **clip_shift(n, n, 8e-3)))
        d = DISORDER_ROOT / "runs" / f"planted{n}_paper_q0p1_nh{n}_s0_pilot" / "spectra.npz"
        if d.exists():
            z = np.load(d); out["rows"].append(dict(where="landed_endpoint_q0p1_s0", **clip_shift(n, n, BIAS_CLIP, W=z["W_final"])))
            out["rows"].append(dict(where="landed_endpoint_q0p1_s0_old_clip", **clip_shift(n, n, 8e-3, W=z["W_final"])))
    # the landed rows' bias reach at the paper's rate: b_absmax at the end of every sigma_q 0.1 and 0.25 row
    reach = {}
    for p in sorted((DISORDER_ROOT / "runs").glob("planted*_paper_q0p*")):
        M, cfg = C.load_run(p); reach[p.name] = dict(b_absmax_S=float(M["b_absmax_S"][-1]), a_absmax_S=float(M["a_absmax_S"][-1]), steps=int(M["step"][-1]), bias_h_rms_V=float(M["bias_h_rms_V"][-1]))
    out["landed_bias_reach"] = reach
    out["landed_b_absmax_max_S"] = max(v["b_absmax_S"] for v in reach.values()) if reach else None
    out["note"] = "the shift is (v0/2) b / (M + b) with M the comparator's conductance sum; at the paper's rate the bias moves by at most rate x 1 = 1.3e-6 S per update, so in 2000 updates it cannot reach the old clip (the landed maximum is landed_b_absmax_max_S): a raised clip alone leaves every landed row's window unchanged"
    jdump(out, ROOT / "clipcheck.json"); print(json.dumps({k: v for k, v in out.items() if k != "landed_bias_reach"}, indent=1))


# ---------------------------------------------------------------------------------------------------------------------
# declaration
# ---------------------------------------------------------------------------------------------------------------------
def cmd_declare(a):
    D.get_rates()
    sig = {f"N{n}": 0.5 / math.sqrt(0.1 * n) for n in (500, 1000, 2000)}
    chk = jload(ROOT / "clipcheck.json") if (ROOT / "clipcheck.json").exists() else {}
    d = dict(
        declared_at=utcnow(), task="clln-e4-rkm-mismatch2",
        base="the comparator-mismatch scout's declaration results/e4_rkm_disorder/declared.json with its four amendments (machines, data, rates, the first-transition estimator with amendment 3's alignment clause, the ft schedule rule, the loss criterion), and under it the off-diagonal and Bachtis scouts'",
        question=dict(part1="does the quenched random field REMOVE the first transition's critical fluctuation or only HIDE it under the pinned comparators' static contribution: the critical peak read on the connected susceptibility of the residual (the pinned pattern's static magnetization subtracted), its Binder ratio and the pinned fraction, at every checkpoint of every landed sigma_q row",
                      part2="can a bias with enough range (the clip raised so a bias can shift its comparator's threshold by 2 sigma_t) cancel the offsets and recover the peak, and at what cost in training time",
                      part3="the reading: remove or hide; recover or not and the cost; the hardware statement (trimming required, or bias learning with a wide enough range suffices); what overturns each"),
        facts_before_any_row=dict(
            stored_moments="a landed chi checkpoint stores chi = N_v var(m) over the pooled chain samples (128 chains x 225 post-burn sweeps), chiabs = N_v (<m^2> - <|m|>^2), mmean, mabs, m2, m4, binder along u1 (experiments/e4_rkm_bachtis.py Run._moments); the per-spin chain means and the samples are not stored (spectra.npz holds the singular values, W_init, W_final, a, b)",
            variance_identity="for any constant pattern c the residual m - c has var(m - c) = var(m): the connected chi of the brief's residual at the pooled level IS the stored chi at every checkpoint (an identity, verified on the replays to roundoff); the quantities that depend on the static pattern are the residual's Binder ratio and chiabs, the within-chain chi, the free-subset chi and the pinned fraction, which need the chain samples",
            bias_reach="the landed sigma_q 0.1 and 0.25 rows' biases end at |b| at most %s S after 2000 updates against the paper's clip 8e-3 S (clipcheck.json landed_bias_reach): the clip never binds inside the first-transition window, so the brief's clip-only arm cannot differ from the landed rows there (its rows are an identity check), and the bias RATE is what a bias-range arm must also raise" % (f"{chk['landed_b_absmax_max_S']:.2e}" if chk.get("landed_b_absmax_max_S") else "6e-4"),
            clip_arithmetic="a bias b shifts its comparator's threshold by (v0/2) b / (M + b), M the comparator's conductance sum (0.40 S at N 500, 0.80 at N 1000 at the init and within 1 percent of it at the first transition, landed M_h_mean_S); 2 sigma_t needs b = 2 sigma_t M / (v0/2 - 2 sigma_t): 0.16 S at N 500 (sigma_t 0.0707 V), 0.20 S at N 1000 (0.05 V); the brief's 0.1 S gives 1.4 and 1.1 sigma_t, so the declared clip is %g S: 3.9 sigma_t at N 500 and 3.8 at N 1000 (clipcheck.json)" % BIAS_CLIP),
        part1=dict(
            rows_landed_pass="every landed Part B row on main (results/e4_rkm_disorder/runs: the planted ladder N 500, 1000, 2000 at sigma_q 0, 0.1, 0.25, 0.5, 1, 2, 4 and mnist28 at 0, 1, 4, both arms, every realization; the paper_q0 controls from results/e4_rkm_bachtis/runs): at every chi checkpoint the stored chi, chiabs, mmean, mabs, binder along u1; the first-transition window (the Bachtis estimator) and inside it the peak of chi, of chiabs, the sign-hopping share (chi - chiabs) / chi at the peak, <m> and the Binder at the peak and at the window's end",
            rows_replayed="the N 500 and N 1000 rows at sigma_q 0.1 and 0.25 (paper and frozen, seeds 0 pilot, 1 and 2 ft: 24 rows), the frozen_q0 rows (6) and the Bachtis paper_q0 controls (planted500 / planted1000 seeds 0 pilot, 1, 2 ft: 6 rows), each rebuilt from the landed config.json (setting, steps, every, rate, tag) with the chain-sample reading on; a replay is accepted as a re-reading of the landed row only when every shared metrics column equals the landed one to the digit at every checkpoint (identity.json: max |difference| of chi_u1, chiabs_u1, mmean_u1, sv1, weff_u1, align_u1, b_absmax_S under 1e-9); N 2000 rows are not replayed (the brief's size cap)",
            observables=["pinned_v_frac, pinned_h_frac_chain: the fraction of spins whose pooled chain mean exceeds 0.9 in magnitude, per layer, at every checkpoint",
                         "chi_pool (= chi, the identity), chi_within (within-chain variance, N_v-normalized), chi_free and chi_free_within (the unpinned spins along u1 restricted and renormalized), cp_u1 (the pinned pattern's projection), binder_res and chiabs_res (the residual with the pinned pattern subtracted), binder_c (fully centered)",
                         "the first-transition peak of each through the row's window (first_window on the raw chi, the same window for every quantity), per configuration the geometric mean over realizations, and the growth N 1000 / N 500 of each at sigma_q 0.1 and 0.25 against the control's growth of the same quantity"],
            predictions=dict(
                removes=dict(residual_peak_q0p1="stays at 4 to 5 and does not grow from N 500 to N 1000 (growth under 1.3; the control's raw growth 23 / 14 = 1.64)", residual_peak_q0p25="no peak (ratio over base under 3 on every realization)",
                             like_for_like="the within-chain and free-subset peaks at sigma_q 0.1 sit under 0.5 of the control's own within-chain and free-subset peaks at both sizes and their growth N 1000 / N 500 is under 1.3"),
                hides=dict(residual_peak_q0p1="recovers the control's growth: 14 at N 500 and 23 at N 1000 within 30 percent (9.8 to 18.2; 16.1 to 29.9)", residual_peak_q0p25="a resolved peak (ratio over base at least 3) on every realization",
                           like_for_like="the free-subset peak at sigma_q 0.1 within 30 percent of the control's free-subset peak at both sizes with the same growth within 30 percent"),
                own_expectation="removes: at sigma_q 0.1 no comparator is pinned by its offset (0.1 sigma_t against the 2 sigma_t pinning scale; the pinned fraction will be the ordered mean mode's, not the offset's) and the raw chi is already the residual's variance, so the peak's loss is a rounding of the transition by the random field's projection on the mean mode (a weak symmetry-breaking field selects the well and removes the sign-hopping share of the control's peak, which the stored chiabs puts at 0.4 to 0.6 of it) plus a reduction of the connected part; the within-chain and free-subset readings should sit under the control's and not grow"),
            decision="removes when the residual peaks at 0.1 fail both of 'hides' clauses and meet 'removes'; hides when the free-subset peak meets its clause; mixed otherwise, quantified by where the within-chain and free-subset peaks sit between the two"),
        part2=dict(
            arms=dict(wide="paper arm, bias clip %g S on a and b (W's clip 8e-3 S), the paper's rate: the brief's arm; seed-0 pilots at sigma_q 0, 0.1, 0.25 and both sizes as the identity check against the landed rows (a wide pilot whose metrics equal the landed row's to the digit at every checkpoint IS that configuration's landed row, and its seeds 1 and 2 are then the landed rows, read from them); its ft rows run only where the identity fails" % BIAS_CLIP,
                      fast="the wide arm with the bias update multiplied by K (W's rate unchanged), K chosen by the probe; sigma_q 0 (the control at the raised clip and rate), 0.1 and 0.25 on d500 and d1000, three dense first-transition realizations each (seed 0 pilot-length, seeds 1 and 2 ft rows on the pilot's schedule)"),
            probe=dict(rows="fast30_q0p1, fast100_q0p1, fast300_q0p1 seed-0 pilots on d500 (2000 updates)", rule="K is the smallest of 30, 100, 300 at which absorb_h_bias (the bias's own absorbed fraction of the hidden offsets, absorption.json's slope) reaches 0.5 by update 800 (before the control's first transition at N 500, about 1000 to 1400 updates); when none reaches it, K 300; the chosen K and the probe's absorption series are recorded in probe.json before any Part 2 pilot beyond the probe runs",
                       arithmetic="|db_j| <= K x rate x 1 per update (the bias statistic difference is at most v0^2); cancelling an offset t_q needs b_j = t_q M_j / (v0/2 - t_q): 8e-3 S at sigma_q 0.1, N 1000 (0.02 S at 0.25), so at K 100 a bias driven at a tenth of its maximum reaches it in about 600 updates"),
            observables=["the first-transition peak (the Bachtis estimator with amendment 3's alignment clause), present or lost, w_eff and step at the peak, per configuration over the three realizations",
                         "the absorbed fraction of the offsets by the biases (absorb_h_bias, absorb_v_bias) and in total (absorb_h_total, absorb_v_total) at the peak's step and at the end (absorption.json and the per-checkpoint series)",
                         "the departures of the mean and the covariance modes against the control's", "the chain-sample quantities of Part 1 on every row", "the training-time cost: the update at which absorb_h_bias crosses 0.5 and 0.7 on the fast rows, times K (the updates the paper's rate would need), against the control's step at the peak"],
            predictions=dict(
                bias_cancels=dict(peak_q0p1="recovers to within 30 percent of the control (14 at N 500, 23 at N 1000) on the fast arm", absorbed="absorb_h_bias above 0.7 at the peak's step", control="the fast sigma_q 0 control's peak within 30 percent of the paper's (the bias rate alone changes nothing)"),
                rate_limited=dict(peak_q0p1="stays at 4 to 5", absorbed="absorb_h_bias under 0.2 at the peak's step"),
                wide="identity with the landed rows to the digit at every checkpoint on every wide pilot (the clip never binds)",
                own_expectation="the wide arm is the identity; on the fast arm the bias absorbs most of the hidden offset by the transition at K 100 (the gradient on b_j is the offset's effect on <y_j>, order sigma_q, so the bias moves toward cancellation at about K x rate x 0.1 per update) and the peak recovers partly: the visible offsets are absorbed by the visible biases the same way, but the mean mode is ALSO a bias direction, so a fast bias can take the mean mode's ordering away from W (the sigma_q 0 fast control decides whether the peak along u1 survives the rate at all); the cost in training time is 50 to 100x the paper's rate over the window, i.e. 50 000 to 100 000 updates at the paper's rate against the transition's 1000"),
            decision="bias_cancels when the fast sigma_q 0.1 peak meets its clause on both sizes and absorb_h_bias exceeds 0.7; rate_limited when both of that branch's clauses hold; partial otherwise, quantified by the absorbed fraction and the peak's recovery; the fast control's own peak is reported beside it and a lost control means the rate, not the offset, removed the peak (stated as such)"),
        compute=dict(lanes="CPU only, single-thread torch, five lanes on logical cores 15, 16, 22, 23, 24 (one lane per core, OMP and torch threads 1, CUDA hidden), no row above N 1000, no GPU process; no pace rule: the replica's pace logged every 30 min with pace.sh 0.5 into pace_log.txt (read-only)",
                     budget="about half a day: bench.json of the disorder scout gives 0.12 h per N 500 row and 0.39 per N 1000 row at a load of 9 (the chain-sample reading adds a few percent); 63 rows, about 20 lane-hours at that pace, 30 under the present load",
                     order=["the probe (3 rows) and the clip check; the Part 1 identity checks and N 500 replays", "Part 2: the wide pilots (6), the fast pilots (6) at the chosen K, the fast ft rows seed 1 (6)", "Part 1: the N 1000 replays (18)", "Part 2: the fast ft rows seed 2 at N 500, then at N 1000"],
                     cut_order=["Part 2's N 1000 third realizations", "Part 2's N 500 third realizations", "Part 1's N 1000 replays of the frozen arm", "Part 1's N 1000 replays of the paper arm (the controls last)"]),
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
def cmd_data(a):
    D.cmd_data(a)
    chk = {}
    for name in ("planted500", "planted1000", "planted2000"):
        mine = C.get_data(name)["spins"]; theirs = np.load(DISORDER_ROOT / "data" / f"{name}.npz")["spins"]
        chk[name] = bool(np.array_equal(mine, theirs))
    jdump(chk, ROOT / "data" / "same_as_disorder.json"); print("same as the disorder scout's sets:", chk)


def cmd_probe(a):
    """Read the probe rows and choose K by the declared rule (probe.json)."""
    out = dict(rule="the smallest K of 30, 100, 300 at which absorb_h_bias reaches 0.5 by update 800 on the d500 fast<K>_q0p1 seed-0 pilot; none: 300", rows={})
    chosen = None
    for K in K_PROBE:
        d = ROOT / "runs" / f"planted500_fast{K}_q0p1_nh500_s0_pilot"
        if not (d / "metrics.csv").exists() or "done" not in open(d / "log.txt").read():
            out["rows"][K] = None; continue
        M, cfg = C.load_run(d); fin = np.isfinite(M["absorb_h_bias"])
        st = M["step"][fin]; hb = M["absorb_h_bias"][fin]; ht = M["absorb_h_total"][fin]; vb = M["absorb_v_bias"][fin]
        i800 = np.where(st <= 800)[0]
        cross = [int(st[j]) for j in np.where(hb >= 0.5)[0][:1]]
        out["rows"][K] = dict(absorb_h_bias_at_800=float(hb[i800[-1]]) if i800.size else None, absorb_h_total_at_800=float(ht[i800[-1]]) if i800.size else None, absorb_v_bias_at_800=float(vb[i800[-1]]) if i800.size else None,
                              first_step_bias_above_0p5=cross[0] if cross else None, absorb_h_bias_end=float(hb[-1]), absorb_h_total_end=float(ht[-1]), b_absmax_end_S=float(M["b_absmax_S"][-1]),
                              series=dict(step=st.tolist(), h_bias=hb.tolist(), h_total=ht.tolist(), v_bias=vb.tolist()))
        if chosen is None and cross and cross[0] <= 800:
            chosen = K
    out["K"] = chosen if chosen is not None else (300 if all(v is not None for v in out["rows"].values()) else None)
    out["chosen_at"] = utcnow()
    jdump(out, ROOT / "probe.json"); print(json.dumps({k: v for k, v in out.items() if k != "rows"}), {K: ({kk: vv for kk, vv in v.items() if kk != "series"} if v else None) for K, v in out["rows"].items()})


def source_dir(src_root, src):
    root = {"disorder": DISORDER_ROOT, "bachtis": BACHTIS_ROOT}[src_root]
    return root / "runs" / src


def cmd_replay(a):
    """Rebuild a landed row from its config.json (the same setting, steps, every, rate, tag and seed, so the same streams), train it under
    this root with the chain-sample reading on (id `<landed id>rp`), then check every shared metrics column against the landed row."""
    sd = source_dir(a.src_root, a.src); cfg = jload(sd / "config.json")
    S = dict(cfg["setting"]); S["chi_schedule"] = [tuple(x) for x in S.get("chi_schedule", [])]
    rates = {cfg["dataset"]: {cfg["arm"]: cfg["rate"]}}
    r = Run(cfg["dataset"], cfg["arm"], cfg["nh"], cfg["seed"], "cpu", S, rates, steps=cfg["steps"], tag=(cfg.get("tag") or "") + "rp", every=cfg["every"])
    r.config.update(replay_of=str(sd), replay_source_root=a.src_root); jdump(r.config, r.dir / "config.json")
    if (r.dir / "metrics.csv").exists() and (r.dir / "log.txt").exists() and "done" in open(r.dir / "log.txt").read() and not a.fresh:
        print("exists", r.id)
    else:
        r.train()
    jdump(identity_check(sd, r.dir), r.dir / "identity.json"); print(json.dumps(jload(r.dir / "identity.json")))


IDENTITY_COLS = ("chi_u1", "chiabs_u1", "mmean_u1", "mabs_u1", "binder_u1", "sv1", "weff_u1", "align_u1", "b_absmax_S", "a_absmax_S", "chih_u1", "tau_u1", "M_h_mean_S")


def identity_check(landed, replay, tol=1e-9):
    """Every shared column of the two metrics files at the steps both hold, to the digit (max |difference|); chi_pool against chi_u1 too."""
    M0, _ = C.load_run(landed); M1, _ = C.load_run(replay)
    s0 = M0["step"].astype(int); s1 = M1["step"].astype(int); common = np.intersect1d(s0, s1)
    i0 = np.searchsorted(s0, common); i1 = np.searchsorted(s1, common)
    out = dict(n_common_steps=int(common.size), n_landed_steps=int(s0.size), n_replay_steps=int(s1.size), max_abs_diff={}, identical=True, tol=tol)
    for col in IDENTITY_COLS:
        if col in M0 and col in M1:
            x0 = M0[col][i0]; x1 = M1[col][i1]; fin = np.isfinite(x0) & np.isfinite(x1)
            d = float(np.max(np.abs(x0[fin] - x1[fin]))) if fin.any() else 0.0
            out["max_abs_diff"][col] = d
            if d > tol or int(fin.sum()) != int((np.isfinite(x0) | np.isfinite(x1)).sum()):
                out["identical"] = False
    if "chi_pool" in M1 and "chi_u1" in M1:
        # chi_u1 is stored in the scout's 1/N_v units (paramagnet 1/N_v); chi_pool in the N_v-normalized units: compare chi_pool with n_v x chi_u1
        fin = np.isfinite(M1["chi_pool"]); cfg = jload(replay / "config.json"); out["chi_pool_minus_nv_chi_max"] = float(np.max(np.abs(M1["chi_pool"][fin] - cfg["n_v"] * M1["chi_u1"][fin]))) if fin.any() else None
    return out


def wide_identity(a=None):
    """The wide pilots against the landed rows of the same configuration (the disorder scout's paper_q<s> pilots, or the Bachtis control at sigma_q 0)."""
    out = {}
    for sh in PART2_SIZES:
        ds, nh = D.shape_of(sh)
        for q in PART2_Q:
            mine = ROOT / "runs" / f"{ds}_wide_{qtag(q)}_nh{nh}_s0_pilot"
            landed = (BACHTIS_ROOT / "runs" / f"{ds}_paper_nh{nh}_s0_pilot") if q == 0 else (DISORDER_ROOT / "runs" / f"{ds}_paper_{qtag(q)}_nh{nh}_s0_pilot")
            if (mine / "metrics.csv").exists() and (landed / "metrics.csv").exists() and "done" in open(mine / "log.txt").read():
                out[mine.name] = dict(landed=str(landed), **identity_check(landed, mine))
    jdump(out, ROOT / "wide_identity.json"); return out


def queue_rows(K=None):
    """The rows in the declared order, as lane lines: `pilot SHAPE ARM SEED`, `run SHAPE ARM SEED ft`, `replay ROOT RUNID`."""
    probe = [f"pilot d500 fast{k}_q0p1 0" for k in K_PROBE]
    rp500, rp1000 = [], []
    for sh, lst in (("d500", rp500), ("d1000", rp1000)):
        ds, nh = D.shape_of(sh)
        # the identity checks first: the Bachtis control seed 1 ft and the disorder paper_q0p1 seed 0 pilot
        lst.append(f"replay bachtis {ds}_paper_nh{nh}_s0_pilot")
        lst.append(f"replay disorder {ds}_paper_q0p1_nh{nh}_s0_pilot")
        for q in PART1_Q:
            for arm in ("paper", "frozen"):
                for s, tag in ((0, "pilot"), (1, "ft"), (2, "ft")):
                    rid = f"{ds}_{arm}_{qtag(q)}_nh{nh}_s{s}_{tag}"
                    if rid != f"{ds}_paper_q0p1_nh{nh}_s0_pilot":
                        lst.append(f"replay disorder {rid}")
        for s, tag in ((0, "pilot"), (1, "ft"), (2, "ft")):
            lst.append(f"replay disorder {ds}_frozen_q0_nh{nh}_s{s}_{tag}")
        for s, tag in ((1, "ft"), (2, "ft")):
            lst.append(f"replay bachtis {ds}_paper_nh{nh}_s{s}_{tag}")
    wide = [f"pilot {sh} wide_{qtag(q)} 0" for sh in PART2_SIZES for q in PART2_Q]
    fast_p, fast1, fast2_500, fast2_1000 = [], [], [], []
    if K:
        fast_p = [f"pilot {sh} fast{K}_{qtag(q)} 0" for sh in PART2_SIZES for q in PART2_Q]
        fast1 = [f"run {sh} fast{K}_{qtag(q)} 1 ft" for sh in PART2_SIZES for q in PART2_Q]
        fast2_500 = [f"run d500 fast{K}_{qtag(q)} 2 ft" for q in PART2_Q]
        fast2_1000 = [f"run d1000 fast{K}_{qtag(q)} 2 ft" for q in PART2_Q]
    layer_arms = [f"hid_{qtag(0.1)}", f"fast{K}h_{qtag(0.1)}", f"fast{K}v_{qtag(0.1)}"] if K else []
    layer_p = [f"pilot {sh} {arm} 0" for sh in PART2_SIZES for arm in layer_arms]
    layer_s = [f"run {sh} {arm} {s} ft" for s in (1, 2) for sh in PART2_SIZES for arm in (layer_arms + [f"vis_{qtag(0.1)}"])]
    trim_p = [f"pilot {sh} trim_{qtag(q)} 0" for sh in PART2_SIZES for q in (0.1, 0.25)] + [f"pilot {sh} vis_{qtag(0.1)} 0" for sh in PART2_SIZES]     # amendment 3: the vis pilots after the trim pilots
    trim_s = [f"run {sh} trim_{qtag(q)} {s} ft" for s in (1, 2) for sh in PART2_SIZES for q in (0.1, 0.25)]
    return dict(probe=probe, replays_500=rp500, wide=wide, fast_pilots=fast_p, layer_pilots=layer_p, trim_pilots=trim_p, fast_seed1=fast1, replays_1000=rp1000, fast_seed2_500=fast2_500, fast_seed2_1000=fast2_1000,
                trim_seeds=trim_s, layer_seeds=layer_s)


def cmd_queue(a):
    K = jload(ROOT / "probe.json").get("K") if (ROOT / "probe.json").exists() else None
    rows = queue_rows(K)
    for name, lines in rows.items():
        (ROOT / f"rows_{name}.txt").write_text("\n".join(lines) + "\n"); print(name, len(lines))
    first = rows["probe"] + rows["replays_500"]
    rest = rows["wide"] + rows["fast_pilots"] + rows["layer_pilots"] + rows["trim_pilots"] + rows["fast_seed1"] + rows["replays_1000"] + rows["fast_seed2_500"] + rows["fast_seed2_1000"] + rows["trim_seeds"] + rows["layer_seeds"]
    (ROOT / "rows_stage1.txt").write_text("\n".join(first) + "\n"); (ROOT / "rows_stage2.txt").write_text("\n".join(rest) + "\n")
    print("stage1", len(first), "stage2", len(rest))


# ---------------------------------------------------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------------------------------------------------
def rows_of(root, pattern="*"):
    out = {}
    for p in sorted((root / "runs").glob(pattern + "/metrics.csv")):
        d = p.parent
        if "bench" in d.name or "smoke" in d.name or not (d / "log.txt").exists() or "done" not in open(d / "log.txt").read():
            continue
        out[d.name] = d
    return out


def window_reading(M, cfg):
    """The first-transition window on the raw chi along u1 (the disorder scout's estimator with amendment 3's clause) and, inside it, the
    peak of every quantity the row carries: the stored moments and, on a replay, the chain-sample columns."""
    dep = base.departures(M, cfg)
    cur = B.curves_of(M, cfg, {int(b): v["step"] for b, v in dep.items() if v["departed"]})
    pf = B.peak_first(cur["u1"])
    u = cur["u1"]; fin_chi = np.isfinite(M["chi_u1"]); steps = M["step"][fin_chi]
    inside = np.isfinite(u.get("chi_first", np.array([np.nan])))
    n_v = cfg["n_v"]
    out = dict(peak_first=pf, n_window=int(inside.sum()), window=[int(u["step"][inside][0]), int(u["step"][inside][-1])] if inside.any() else None, departures={b: v["step"] for b, v in dep.items()})
    if pf:
        ip = int(np.where(u["step"] == pf["step_at_peak"])[0][0]); pf["align_at_peak"] = float(u["align"][ip])
        pf["present"] = bool(pf["ratio_peak_over_base"] >= 3.0 and pf["first_mode"] == 0 and pf["align_at_peak"] >= 0.8)
        pf["present_ratio_only"] = bool(pf["ratio_peak_over_base"] >= 3.0 and pf["first_mode"] == 0)
        pf["chiabs_at_peak"] = float(u["chiabs"][ip]); pf["mmean_at_peak"] = float(u["mmean"][ip]); pf["mabs_at_peak"] = float(u["mabs"][ip]); pf["binder_at_peak"] = float(u["binder"][ip])
        pf["sign_share_at_peak"] = float((u["chi"][ip] - u["chiabs"][ip]) / max(u["chi"][ip], 1e-30))
        pf["nv_mmean2_at_peak"] = float(n_v * u["mmean"][ip] ** 2)
        iend = int(np.where(inside)[0][-1]); pf["binder_at_window_end"] = float(u["binder"][iend]); pf["mmean_at_window_end"] = float(u["mmean"][iend]); pf["step_window_end"] = int(u["step"][iend])
    # the chain-sample columns (replays and this task's rows): series on the chi checkpoints and the peak inside the window
    series = {}
    if "chi_within" in M:
        for key in EXTRA_KEYS:
            if key in M:
                series[key] = M[key][fin_chi].tolist()
        series["step"] = steps.tolist(); series["w"] = M["weff_u1"][fin_chi].tolist(); series["chi"] = (n_v * M["chi_u1"][fin_chi]).tolist(); series["chiabs"] = (n_v * M["chiabs_u1"][fin_chi]).tolist()
        series["inside"] = inside.tolist()
        if pf and inside.any():
            ext = {}
            for key in ("chi_pool", "chi_within", "chi_free", "chi_free_within", "chih_within", "chiabs_res"):
                y = M[key][fin_chi].copy(); y[~inside] = np.nan
                if np.isfinite(y).any():
                    i = int(np.nanargmax(y)); ext[f"{key}_peak"] = float(y[i]); ext[f"{key}_step_at_peak"] = int(steps[i]); ext[f"{key}_base"] = float(y[np.where(np.isfinite(y))[0][0]])
                    ext[f"{key}_ratio_over_base"] = float(y[i] / max(ext[f"{key}_base"], 1e-30))
            ip = int(np.where(steps == pf["step_at_peak"])[0][0])
            for key in ("pinned_v_frac", "pinned_h_frac_chain", "binder_res", "binder_c", "cp_u1", "u1_free_norm2", "n_free", "chi_within", "chi_free", "chi_free_within", "mmean_chainsd"):
                if key in M:
                    ext[f"{key}_at_chi_peak"] = float(M[key][fin_chi][ip])
            ext["pinned_v_frac_end"] = float(M["pinned_v_frac"][fin_chi][-1]); ext["pinned_v_frac_max_in_window"] = float(np.nanmax(M["pinned_v_frac"][fin_chi][inside]))
            out["extra"] = ext
    out["series"] = series
    return out


def realization(d, source_root=None):
    M, cfg = C.load_run(d)
    r = dict(id=d.name, root=str(source_root or ""), dataset=cfg["dataset"], arm=cfg["arm"], nh=cfg["nh"], n_v=cfg["n_v"], N=cfg["N"], seed=cfg["seed"], steps=int(M["step"][-1]),
             sigma_q=cfg.get("sigma_q", 0.0), freeze_bias=cfg.get("freeze_bias", False), model=cfg["spec"]["model"], bias_clip=cfg.get("bias_clip", 8e-3), bias_rate_mult=cfg.get("bias_rate_mult", 1.0), offset_layer=cfg.get("offset_layer", "both"), trim=cfg.get("trim", False),
             source="pilot" if "_pilot" in d.name else ("full" if d.name.endswith("_full") else "ft"), seconds=float(M["t"][-1]))
    r.update(window_reading(M, cfg))
    if "absorb_h_total" in M or "absorb_v_total" in M:
        key0 = "absorb_h_total" if "absorb_h_total" in M else "absorb_v_total"
        fin = np.isfinite(M[key0]); st = M["step"][fin]
        if "absorb_h_total" not in M:
            M["absorb_h_total"] = np.full(M["step"].size, np.nan); M["absorb_h_bias"] = np.full(M["step"].size, np.nan)
        nan = np.full(int(fin.sum()), np.nan)
        ab = dict(step=st.tolist(), h_total=M["absorb_h_total"][fin].tolist(), h_bias=M["absorb_h_bias"][fin].tolist(), v_total=(M["absorb_v_total"][fin] if "absorb_v_total" in M else nan).tolist(),
                  v_bias=(M["absorb_v_bias"][fin] if "absorb_v_bias" in M else nan).tolist(), b_absmax=M["b_absmax_S"][fin].tolist())
        r["absorption_series"] = ab
        end = dict(h_total=ab["h_total"][-1], h_bias=ab["h_bias"][-1], v_total=ab["v_total"][-1], v_bias=ab["v_bias"][-1], b_absmax_S=ab["b_absmax"][-1], step=int(st[-1]))
        r["absorption_end"] = end
        if r["peak_first"]:
            ip = int(np.argmin(np.abs(st - r["peak_first"]["step_at_peak"])))
            r["absorption_at_peak"] = dict(h_total=ab["h_total"][ip], h_bias=ab["h_bias"][ip], v_total=ab["v_total"][ip], v_bias=ab["v_bias"][ip], step=int(st[ip]))
        for thr in (0.5, 0.7):
            j = np.where(np.array(ab["h_bias"]) >= thr)[0]
            r[f"step_bias_absorbs_{str(thr).replace('.', 'p')}"] = int(st[j[0]]) if j.size else None
            j = np.where(np.array(ab["v_bias"]) >= thr)[0]
            r[f"step_vbias_absorbs_{str(thr).replace('.', 'p')}"] = int(st[j[0]]) if j.size else None
    if (d / "identity.json").exists():
        r["identity"] = jload(d / "identity.json")
    return r


def gstats(vals):
    return O.gstats(vals)


def config_key(r):
    return f"{r['dataset']}_nh{r['nh']}_{'frozen' if r['freeze_bias'] else 'paper'}_{qtag(r['sigma_q'])}"


def cmd_analyze(a):
    # ----- Part 1a: the landed rows (every size) from the stored moments
    landed = []
    for name, d in rows_of(DISORDER_ROOT).items():
        cfg = jload(d / "config.json")
        if cfg["spec"]["model"] != "rkm":
            continue
        landed.append(realization(d, "disorder"))
    for name, d in rows_of(BACHTIS_ROOT, "planted*_paper_nh*").items():
        cfg = jload(d / "config.json")
        if cfg["nh"] == cfg["n_v"] and cfg["dataset"] in ("planted500", "planted1000", "planted2000"):
            landed.append(realization(d, "bachtis"))
    for name, d in rows_of(BACHTIS_ROOT, "mnist28_paper_nh784*").items():
        landed.append(realization(d, "bachtis"))
    tab1a = {}
    for r in landed:
        if r["source"] == "full":
            continue
        tab1a.setdefault(config_key(r), []).append(r)
    part1a = {}
    for key, rs in sorted(tab1a.items()):
        ok = [r for r in rs if r["peak_first"] and r["peak_first"]["present"]]
        anyp = [r for r in rs if r["peak_first"]]
        e = dict(dataset=rs[0]["dataset"], n_v=rs[0]["n_v"], nh=rs[0]["nh"], arm="frozen" if rs[0]["freeze_bias"] else "paper", sigma_q=rs[0]["sigma_q"], n=len(rs), n_present=len(ok),
                 chi_peak=gstats([r["peak_first"]["chi_peak"] for r in ok]), chi_peak_any=gstats([r["peak_first"]["chi_peak"] for r in anyp]),
                 chiabs_at_peak=gstats([max(r["peak_first"]["chiabs_at_peak"], 1e-6) for r in anyp]), chiabs_peak=gstats([max(r["peak_first"]["chiabs_peak"], 1e-6) for r in anyp]))
        for q in ("sign_share_at_peak", "mmean_at_peak", "nv_mmean2_at_peak", "mabs_at_peak", "binder_at_peak", "binder_at_window_end", "mmean_at_window_end", "align_at_peak", "step_at_peak", "ratio_peak_over_base"):
            vals = [r["peak_first"][q] for r in anyp if r["peak_first"].get(q) is not None]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["realizations"] = [dict(id=r["id"], seed=r["seed"], source=r["source"], peak_first=r["peak_first"]) for r in rs]
        part1a[key] = e
    # ----- Part 1b: the replays (identity, then the chain-sample reading)
    mine = [realization(d, "mismatch2") for d in rows_of(ROOT).values()]
    replays = [r for r in mine if r["id"].endswith("rp")]
    ident = dict(n=len(replays), n_identical=sum(1 for r in replays if r.get("identity", {}).get("identical")), max_abs_diff_over_all={}, chi_pool_minus_nv_chi_max=None)
    for r in replays:
        for col, v in r.get("identity", {}).get("max_abs_diff", {}).items():
            ident["max_abs_diff_over_all"][col] = max(ident["max_abs_diff_over_all"].get(col, 0.0), v)
        v = r.get("identity", {}).get("chi_pool_minus_nv_chi_max")
        if v is not None:
            ident["chi_pool_minus_nv_chi_max"] = max(ident["chi_pool_minus_nv_chi_max"] or 0.0, v)
    ident["not_identical"] = [dict(id=r["id"], max_abs_diff=r["identity"]["max_abs_diff"]) for r in replays if not r.get("identity", {}).get("identical")]
    tab1b = {}
    for r in replays:
        tab1b.setdefault(config_key(r), []).append(r)
    part1b = {}
    for key, rs in sorted(tab1b.items()):
        e = dict(dataset=rs[0]["dataset"], n_v=rs[0]["n_v"], nh=rs[0]["nh"], arm="frozen" if rs[0]["freeze_bias"] else "paper", sigma_q=rs[0]["sigma_q"], n=len(rs),
                 n_present=sum(1 for r in rs if r["peak_first"] and r["peak_first"]["present"]), chi_peak_any=gstats([r["peak_first"]["chi_peak"] for r in rs if r["peak_first"]]))
        for q in ("chi_within_peak", "chi_free_peak", "chi_free_within_peak", "chih_within_peak", "chiabs_res_peak", "chi_within_ratio_over_base", "chi_free_ratio_over_base", "chi_free_within_ratio_over_base"):
            vals = [r["extra"][q] for r in rs if r.get("extra") and r["extra"].get(q) is not None and np.isfinite(r["extra"][q])]
            e[q] = gstats([max(v, 1e-6) for v in vals]) if vals else None
        for q in ("pinned_v_frac_at_chi_peak", "pinned_h_frac_chain_at_chi_peak", "pinned_v_frac_end", "pinned_v_frac_max_in_window", "binder_res_at_chi_peak", "binder_c_at_chi_peak", "cp_u1_at_chi_peak", "u1_free_norm2_at_chi_peak", "mmean_chainsd_at_chi_peak", "chi_within_at_chi_peak", "chi_free_at_chi_peak"):
            vals = [r["extra"][q] for r in rs if r.get("extra") and r["extra"].get(q) is not None and np.isfinite(r["extra"][q])]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["realizations"] = [dict(id=r["id"], seed=r["seed"], source=r["source"], peak_first=r["peak_first"], extra=r.get("extra"), identical=r.get("identity", {}).get("identical")) for r in rs]
        part1b[key] = e
    # the growth N 1000 / N 500 per quantity and arm at each sigma_q, with the control's
    growth = {}
    for arm in ("paper", "frozen"):
        for q in (0.0,) + PART1_Q:
            k5 = f"planted500_nh500_{arm}_{qtag(q)}"; k1 = f"planted1000_nh1000_{arm}_{qtag(q)}"
            if k5 in part1b and k1 in part1b:
                g = {}
                for quant in ("chi_peak_any", "chi_within_peak", "chi_free_peak", "chi_free_within_peak", "chih_within_peak", "chiabs_res_peak"):
                    a5, a1 = part1b[k5].get(quant), part1b[k1].get(quant)
                    if a5 and a1:
                        g[quant] = dict(n500=a5["gmean"], n1000=a1["gmean"], growth=a1["gmean"] / a5["gmean"])
                growth[f"{arm}_{qtag(q)}"] = g
    # the verdict clauses of Part 1
    verdict1 = {}
    for arm in ("paper", "frozen"):
        c5 = part1b.get(f"planted500_nh500_{arm}_q0"); c1 = part1b.get(f"planted1000_nh1000_{arm}_q0")
        r5 = part1b.get(f"planted500_nh500_{arm}_q0p1"); r1 = part1b.get(f"planted1000_nh1000_{arm}_q0p1"); r25 = [part1b.get(f"planted{n}_nh{n}_{arm}_q0p25") for n in (500, 1000)]
        v = {}
        if r5 and r1:
            pk = (r5["chi_peak_any"]["gmean"] if r5["chi_peak_any"] else None, r1["chi_peak_any"]["gmean"] if r1["chi_peak_any"] else None)
            v["residual_peak_q0p1"] = pk; v["residual_growth_q0p1"] = (pk[1] / pk[0]) if pk[0] and pk[1] else None
            v["removes_residual"] = bool(pk[0] and pk[1] and pk[0] <= 6 and pk[1] <= 6 and pk[1] / pk[0] < 1.3)
            v["hides_residual"] = bool(pk[0] and pk[1] and 9.8 <= pk[0] <= 18.2 and 16.1 <= pk[1] <= 29.9)
            for quant in ("chi_within_peak", "chi_free_peak", "chi_free_within_peak"):
                if c5 and c1 and c5.get(quant) and c1.get(quant) and r5.get(quant) and r1.get(quant):
                    v[quant] = dict(control=(c5[quant]["gmean"], c1[quant]["gmean"]), q0p1=(r5[quant]["gmean"], r1[quant]["gmean"]),
                                    ratio_to_control=(r5[quant]["gmean"] / c5[quant]["gmean"], r1[quant]["gmean"] / c1[quant]["gmean"]),
                                    growth_control=c1[quant]["gmean"] / c5[quant]["gmean"], growth_q0p1=r1[quant]["gmean"] / r5[quant]["gmean"])
            if "chi_free_peak" in v:
                x = v["chi_free_peak"]
                v["hides_free_subset"] = bool(all(0.7 <= t <= 1.3 for t in x["ratio_to_control"]) and 0.7 <= x["growth_q0p1"] / x["growth_control"] <= 1.3)
                v["removes_like_for_like"] = bool(all(t < 0.5 for t in x["ratio_to_control"]) and x["growth_q0p1"] < 1.3 and all(t < 0.5 for t in v["chi_within_peak"]["ratio_to_control"]) if "chi_within_peak" in v else False)
        v["q0p25_present"] = [(e["n_present"], e["n"]) if e else None for e in r25]
        verdict1[arm] = v
    # ----- Part 2
    p2 = [r for r in mine if not r["id"].endswith("rp")]
    tab2 = {}
    for r in p2:
        tab2.setdefault(f"{r['dataset']}_nh{r['nh']}_{r['arm']}", []).append(r)
    part2 = {}
    for key, rs in sorted(tab2.items()):
        ok = [r for r in rs if r["peak_first"] and r["peak_first"]["present"]]
        anyp = [r for r in rs if r["peak_first"]]
        e = dict(dataset=rs[0]["dataset"], n_v=rs[0]["n_v"], nh=rs[0]["nh"], arm=rs[0]["arm"], sigma_q=rs[0]["sigma_q"], bias_clip=rs[0]["bias_clip"], bias_rate_mult=rs[0]["bias_rate_mult"], offset_layer=rs[0]["offset_layer"], n=len(rs), n_present=len(ok),
                 n_present_ratio_only=sum(1 for r in anyp if r["peak_first"]["present_ratio_only"]), chi_peak=gstats([r["peak_first"]["chi_peak"] for r in ok]), chi_peak_any=gstats([r["peak_first"]["chi_peak"] for r in anyp]))
        for q in ("align_at_peak", "step_at_peak", "w_at_peak", "ratio_peak_over_base", "sign_share_at_peak", "binder_at_peak"):
            vals = [r["peak_first"][q] for r in anyp if r["peak_first"].get(q) is not None]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        for q in ("h_total", "h_bias", "v_total", "v_bias"):
            vals = [r["absorption_at_peak"][q] for r in rs if r.get("absorption_at_peak")]
            e[f"absorb_{q}_at_peak_mean"] = float(np.mean(vals)) if vals else None
            vals = [r["absorption_end"][q] for r in rs if r.get("absorption_end")]
            e[f"absorb_{q}_end_mean"] = float(np.mean(vals)) if vals else None
        for thr in ("0p5", "0p7"):
            for lay in ("bias", "vbias"):
                vals = [r[f"step_{lay}_absorbs_{thr}"] for r in rs if r.get(f"step_{lay}_absorbs_{thr}") is not None]
                e[f"step_{lay}_absorbs_{thr}_mean"] = float(np.mean(vals)) if vals else None; e[f"n_{lay}_absorbs_{thr}"] = len(vals)
                e[f"updates_at_paper_rate_{lay}_{thr}"] = (e[f"step_{lay}_absorbs_{thr}_mean"] * rs[0]["bias_rate_mult"]) if vals else None
        vals = [r["absorption_end"]["b_absmax_S"] for r in rs if r.get("absorption_end")]
        e["b_absmax_end_mean_S"] = float(np.mean(vals)) if vals else None
        for b in range(3):
            vals = [r["departures"].get(str(b)) for r in rs if r["source"] != "ft" and r["departures"].get(str(b)) is not None]
            e[f"dep{b}_mean"] = float(np.mean(vals)) if vals else None
        for q in ("pinned_v_frac_at_chi_peak", "pinned_h_frac_chain_at_chi_peak", "chi_within_at_chi_peak", "chi_free_at_chi_peak"):
            vals = [r["extra"][q] for r in rs if r.get("extra") and r["extra"].get(q) is not None and np.isfinite(r["extra"][q])]
            e[f"{q}_mean"] = float(np.mean(vals)) if vals else None
        e["realizations"] = [dict(id=r["id"], seed=r["seed"], source=r["source"], peak_first=r["peak_first"], absorption_at_peak=r.get("absorption_at_peak"), absorption_end=r.get("absorption_end"),
                                  step_bias_absorbs_0p5=r.get("step_bias_absorbs_0p5"), step_bias_absorbs_0p7=r.get("step_bias_absorbs_0p7"), extra=r.get("extra"), departures=r["departures"]) for r in rs]
        part2[key] = e
    probe = jload(ROOT / "probe.json") if (ROOT / "probe.json").exists() else None
    K = probe.get("K") if probe else None
    controls = {n: part1a.get(f"planted{n}_nh{n}_paper_q0") for n in (500, 1000)}
    verdict2 = dict(K=K)
    if K:
        for n in (500, 1000):
            f1 = part2.get(f"planted{n}_nh{n}_fast{K}_q0p1"); f0 = part2.get(f"planted{n}_nh{n}_fast{K}_q0"); c = controls[n]
            cpk = c["chi_peak"]["gmean"] if c and c.get("chi_peak") else None
            v = dict(control_peak=cpk, fast_control_peak=f0["chi_peak_any"]["gmean"] if f0 and f0.get("chi_peak_any") else None, fast_control_present=(f0["n_present"], f0["n"]) if f0 else None,
                     fast_q0p1_peak=f1["chi_peak_any"]["gmean"] if f1 and f1.get("chi_peak_any") else None, fast_q0p1_present=(f1["n_present"], f1["n"]) if f1 else None,
                     absorb_h_bias_at_peak=f1.get("absorb_h_bias_at_peak_mean") if f1 else None, absorb_h_total_at_peak=f1.get("absorb_h_total_at_peak_mean") if f1 else None,
                     absorb_h_bias_end=f1.get("absorb_h_bias_end_mean") if f1 else None)
            if v["fast_q0p1_peak"] and cpk:
                v["recovers_within_30pct"] = bool(0.7 * cpk <= v["fast_q0p1_peak"] <= 1.3 * cpk)
                v["stays_4_to_5"] = bool(v["fast_q0p1_peak"] <= 6)
            if v["fast_control_peak"] and cpk:
                v["fast_control_within_30pct"] = bool(0.7 * cpk <= v["fast_control_peak"] <= 1.3 * cpk)
            verdict2[f"N{n}"] = v
    wide = wide_identity()
    verdict2["wide_identity"] = {k: v["identical"] for k, v in wide.items()}
    res = dict(part1a=part1a, part1b=part1b, growth=growth, verdict1=verdict1, identity=ident, part2=part2, verdict2=verdict2, probe={k: v for k, v in (probe or {}).items() if k != "rows"},
               clipcheck={k: v for k, v in (jload(ROOT / "clipcheck.json") if (ROOT / "clipcheck.json").exists() else {}).items() if k != "landed_bias_reach"},
               realizations=[{k: v for k, v in r.items() if k not in ("series", "absorption_series")} for r in mine],
               note="first-transition chi along u1 in the N_v normalization (paramagnet 1); the window the Bachtis estimator's on the raw chi; the controls from results/e4_rkm_bachtis/runs; the landed sigma_q rows from results/e4_rkm_disorder/runs")
    jdump(res, ROOT / "analysis.json")
    jdump(dict(replays={r["id"]: r["series"] for r in replays if r.get("series")}, part2={r["id"]: dict(series=r["series"], absorption=r.get("absorption_series")) for r in p2}), ROOT / "series.json")
    write_tables(res)


def f3(x, fmt="{:.3g}"):
    return fmt.format(x) if x is not None and (not isinstance(x, float) or np.isfinite(x)) else "-"


def gm(e):
    return f3(e["gmean"], "{:.1f}") if e else "-"


def write_tables(res):
    L = ["# Part 1a: the landed rows' first-transition peak from the stored moments (analysis.json part1a): chi = N_v var(m) pooled over the chain, chiabs = N_v (<m^2> - <|m|>^2) at the chi peak, the sign-hopping share (chi - chiabs) / chi, N_v <m>^2 and the Binder ratio at the peak", "",
         "| dataset | N | arm | sigma_q | n | present | chi peak (present) | chi peak (any) | chiabs at peak | chiabs peak | sign share | N_v <m>^2 at peak | |<m>| at peak | Binder at peak | Binder at window end | align | step |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(res["part1a"].items(), key=lambda kv: (kv[1]["dataset"] != "mnist28", kv[1]["n_v"], kv[1]["arm"] != "paper", kv[1]["sigma_q"])):
        L.append(f"| {e['dataset']} | {e['n_v']} | {e['arm']} | {e['sigma_q']:g} | {e['n']} | {e['n_present']} | {gm(e['chi_peak'])} | {gm(e['chi_peak_any'])} | {gm(e['chiabs_at_peak'])} | {gm(e['chiabs_peak'])} | {f3(e['sign_share_at_peak_mean'], '{:.2f}')} | {f3(e['nv_mmean2_at_peak_mean'], '{:.2f}')} | {f3(abs(e['mmean_at_peak_mean']) if e['mmean_at_peak_mean'] is not None else None, '{:.3f}')} | {f3(e['binder_at_peak_mean'], '{:.2f}')} | {f3(e['binder_at_window_end_mean'], '{:.2f}')} | {f3(e['align_at_peak_mean'], '{:.2f}')} | {f3(e['step_at_peak_mean'], '{:.0f}')} |")
    I = res["identity"]
    L += ["", f"# Part 1b: the replays (analysis.json part1b, identity): {I['n_identical']} of {I['n']} replays identical to their landed rows to the digit (max |difference| over every shared column {json.dumps({k: f'{v:.1e}' for k, v in I['max_abs_diff_over_all'].items()})}; chi_pool minus N_v chi_u1 at most {f3(I['chi_pool_minus_nv_chi_max'], '{:.1e}')})", ""]
    if I["not_identical"]:
        L.append(f"NOT identical: {json.dumps(I['not_identical'])}"); L.append("")
    L += ["| dataset | N | arm | sigma_q | n | raw chi peak | within-chain chi peak | free-subset chi peak | free within | hidden within | chiabs_res peak | pinned v at peak | pinned v max in window | pinned v end | pinned h at peak | Binder res at peak | Binder centered | cp (pinned pattern on u1) | u1 share on free spins |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(res["part1b"].items(), key=lambda kv: (kv[1]["n_v"], kv[1]["arm"] != "paper", kv[1]["sigma_q"])):
        L.append(f"| {e['dataset']} | {e['n_v']} | {e['arm']} | {e['sigma_q']:g} | {e['n']} | {gm(e['chi_peak_any'])} | {gm(e['chi_within_peak'])} | {gm(e['chi_free_peak'])} | {gm(e['chi_free_within_peak'])} | {gm(e['chih_within_peak'])} | {gm(e['chiabs_res_peak'])} | {f3(e['pinned_v_frac_at_chi_peak_mean'], '{:.3f}')} | {f3(e['pinned_v_frac_max_in_window_mean'], '{:.3f}')} | {f3(e['pinned_v_frac_end_mean'], '{:.3f}')} | {f3(e['pinned_h_frac_chain_at_chi_peak_mean'], '{:.3f}')} | {f3(e['binder_res_at_chi_peak_mean'], '{:.2f}')} | {f3(e['binder_c_at_chi_peak_mean'], '{:.2f}')} | {f3(e['cp_u1_at_chi_peak_mean'], '{:.4f}')} | {f3(e['u1_free_norm2_at_chi_peak_mean'], '{:.3f}')} |")
    L += ["", "# Part 1b: the growth N 1000 / N 500 of each peak per arm and sigma_q (analysis.json growth)", "", "| arm, sigma_q | raw chi | within-chain | free subset | free within | hidden within | chiabs_res |", "|---|---|---|---|---|---|---|"]
    for key, g in res["growth"].items():
        L.append(f"| {key} | " + " | ".join(f"{f3(g[q]['n500'], '{:.1f}')} to {f3(g[q]['n1000'], '{:.1f}')} (x{f3(g[q]['growth'], '{:.2f}')})" if q in g else "-" for q in ("chi_peak_any", "chi_within_peak", "chi_free_peak", "chi_free_within_peak", "chih_within_peak", "chiabs_res_peak")) + " |")
    L += ["", f"Part 1 verdict clauses (analysis.json verdict1): {json.dumps(res['verdict1'], default=str)}"]
    L += ["", "# Part 2: the bias-range arms (analysis.json part2); the control is the Bachtis paper ladder (Part 1a, sigma_q 0); K from probe.json", "",
          "| dataset | N | arm | sigma_q | offsets on | clip | K | n | present (ratio only) | chi peak (present) | peaks (any) | align | w_eff at peak | step at peak | peak / base | absorb h bias / total at peak | absorb v bias / total at peak | absorb h bias / total end | b max end (S) | step bias absorbs 0.5 / 0.7 | at the paper's rate | departures mean / 1 / 2 | pinned v / h at peak |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, e in sorted(res["part2"].items(), key=lambda kv: (kv[1]["n_v"], kv[1]["bias_rate_mult"], kv[1]["sigma_q"])):
        ca = e["chi_peak_any"]
        L.append(f"| {e['dataset']} | {e['n_v']} | {e['arm']} | {e['sigma_q']:g} | {e['offset_layer']} | {e['bias_clip']:g} | {e['bias_rate_mult']:g} | {e['n']} | {e['n_present']} ({e['n_present_ratio_only']}) | {gm(e['chi_peak'])} | {', '.join(f'{v:.1f}' for v in ca['values']) if ca else '-'} | {f3(e['align_at_peak_mean'], '{:.2f}')} | {f3(e['w_at_peak_mean'], '{:.3f}')} | {f3(e['step_at_peak_mean'], '{:.0f}')} | {f3(e['ratio_peak_over_base_mean'], '{:.1f}')} | {f3(e['absorb_h_bias_at_peak_mean'], '{:.3f}')} / {f3(e['absorb_h_total_at_peak_mean'], '{:.3f}')} | {f3(e['absorb_v_bias_at_peak_mean'], '{:.3f}')} / {f3(e['absorb_v_total_at_peak_mean'], '{:.3f}')} | {f3(e['absorb_h_bias_end_mean'], '{:.3f}')} / {f3(e['absorb_h_total_end_mean'], '{:.3f}')} | {f3(e['b_absmax_end_mean_S'], '{:.2e}')} | h {f3(e['step_bias_absorbs_0p5_mean'], '{:.0f}')} ({e['n_bias_absorbs_0p5']}) / {f3(e['step_bias_absorbs_0p7_mean'], '{:.0f}')} ({e['n_bias_absorbs_0p7']}); v {f3(e['step_vbias_absorbs_0p5_mean'], '{:.0f}')} ({e['n_vbias_absorbs_0p5']}) / {f3(e['step_vbias_absorbs_0p7_mean'], '{:.0f}')} ({e['n_vbias_absorbs_0p7']}) | h {f3(e['updates_at_paper_rate_bias_0p5'], '{:.0f}')} / {f3(e['updates_at_paper_rate_bias_0p7'], '{:.0f}')}; v {f3(e['updates_at_paper_rate_vbias_0p5'], '{:.0f}')} / {f3(e['updates_at_paper_rate_vbias_0p7'], '{:.0f}')} | {f3(e['dep0_mean'], '{:.0f}')} / {f3(e['dep1_mean'], '{:.0f}')} / {f3(e['dep2_mean'], '{:.0f}')} | {f3(e['pinned_v_frac_at_chi_peak_mean'], '{:.3f}')} / {f3(e['pinned_h_frac_chain_at_chi_peak_mean'], '{:.3f}')} |")
    L += ["", f"Part 2 verdict clauses (analysis.json verdict2): {json.dumps(res['verdict2'], default=str)}", "", f"probe: {json.dumps(res['probe'], default=str)}", "", f"clip check: {json.dumps(res['clipcheck'], default=str)}"]
    (ROOT / "tables.md").write_text("\n".join(L) + "\n"); print("\n".join(L))


def cmd_figures(a):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    (ROOT / "figures").mkdir(exist_ok=True)
    res = jload(ROOT / "analysis.json"); ser = jload(ROOT / "series.json")
    # 1. Part 1b: raw, within-chain and free-subset chi against w_eff on the replays, per size and arm, sigma_q 0 / 0.1 / 0.25 (seed-0 pilots)
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for j, n in enumerate((500, 1000)):
        for i, arm in enumerate(("paper", "frozen")):
            for q, col in ((0.0, "C0"), (0.1, "C1"), (0.25, "C2")):
                rid = f"planted{n}_{arm}_{qtag(q)}_nh{n}_s0_pilotrp" if (q > 0 or arm == "frozen") else f"planted{n}_paper_nh{n}_s0_pilotrp"
                s = ser["replays"].get(rid)
                if not s:
                    continue
                w = np.array(s["w"]); ins = np.array(s["inside"], dtype=bool)
                ax[i, j].plot(w, s["chi"], "-", color=col, lw=1.2, label=f"sigma_q {q:g}: raw chi")
                ax[i, j].plot(w, s["chi_within"], "--", color=col, lw=1.0, label=f"sigma_q {q:g}: within-chain")
                ax[i, j].plot(w, s["chi_free"], ":", color=col, lw=1.2, label=f"sigma_q {q:g}: free subset")
                if ins.any():
                    ax[i, j].axvspan(w[ins].min(), w[ins].max(), color=col, alpha=0.06)
            ax[i, j].axvline(1.0, color="k", ls=":", lw=0.8); ax[i, j].set_yscale("log"); ax[i, j].set_xlabel("w_eff of u1"); ax[i, j].set_ylabel("chi along u1 (N normalization)"); ax[i, j].set_title(f"{arm} biases, N {n}: seed-0 replays (shaded: the first windows)", fontsize=9); ax[i, j].legend(fontsize=6); ax[i, j].set_xlim(0.5, 1.8)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_rises.png", dpi=120); plt.close(fig)
    # 2. Part 1b: the pinned fraction and the Binder ratios against the step
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    for n, ls in ((500, "-"), (1000, "--")):
        for q, col in ((0.0, "C0"), (0.1, "C1"), (0.25, "C2")):
            rid = f"planted{n}_paper_{qtag(q)}_nh{n}_s0_pilotrp" if q > 0 else f"planted{n}_paper_nh{n}_s0_pilotrp"
            s = ser["replays"].get(rid)
            if not s:
                continue
            ax[0].plot(s["step"], s["pinned_v_frac"], ls, color=col, lw=1.0, label=f"N {n} sigma_q {q:g} visible"); ax[0].plot(s["step"], s["pinned_h_frac_chain"], ls, color=col, lw=0.6, alpha=0.5)
            ax[1].plot(s["step"], s["binder_c"], ls, color=col, lw=1.0, label=f"N {n} sigma_q {q:g}")
            ax[2].plot(s["step"], np.abs(np.array(s["cp_u1"])) * np.sqrt(n), ls, color=col, lw=1.0, label=f"N {n} sigma_q {q:g}")
    ax[0].set_ylabel("pinned fraction (|<s_i>| > 0.9; thin: hidden)"); ax[1].set_ylabel("Binder ratio, fully centered (3 Gaussian, 1 two-delta)"); ax[2].set_ylabel("|c_p| sqrt(N): the pinned pattern on u1")
    for x_ in ax:
        x_.set_xlabel("update"); x_.legend(fontsize=6)
    ax[0].set_title("paper arm, seed-0 replays", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_pinned.png", dpi=120); plt.close(fig)
    # 3. Part 1a and 1b: the peaks against sigma_q per size (raw, within, free) with the controls
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for i, arm in enumerate(("paper", "frozen")):
        for n, col in ((500, "C0"), (1000, "C1"), (2000, "C2")):
            qs, raw, ql, rl = [], [], [], []
            for key, e in res["part1a"].items():
                if e["n_v"] == n and e["dataset"].startswith("planted") and e["arm"] == arm:
                    if e.get("chi_peak"):
                        qs.append(max(e["sigma_q"], 0.03)); raw.append(e["chi_peak"]["gmean"])
                    elif e.get("chi_peak_any"):
                        ql.append(max(e["sigma_q"], 0.03)); rl.append(e["chi_peak_any"]["gmean"])
            o = np.argsort(qs); ax[i].plot(np.array(qs)[o], np.array(raw)[o], "o-", color=col, label=f"N {n}: raw chi (landed; hollow: lost rows, the largest chi event in the window)")
            ax[i].plot(ql, rl, "o", color=col, mfc="none", ms=7)
            for quant, mk in (("chi_within_peak", "s--"), ("chi_free_peak", "^:")):
                qs2, v2 = [], []
                for key, e in res["part1b"].items():
                    if e["n_v"] == n and e["arm"] == arm and e.get(quant):
                        qs2.append(max(e["sigma_q"], 0.03)); v2.append(e[quant]["gmean"])
                if qs2:
                    o = np.argsort(qs2); ax[i].plot(np.array(qs2)[o], np.array(v2)[o], mk, color=col, ms=6, label=f"N {n}: {quant.replace('_peak', '').replace('_', ' ')} (replays)")
        ax[i].set_xscale("log"); ax[i].set_yscale("log"); ax[i].set_xlabel("sigma_q / sigma_t (the control at 0.03)"); ax[i].set_ylabel("first-transition peak"); ax[i].set_title(f"{arm} biases", fontsize=9); ax[i].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part1_peaks.png", dpi=120); plt.close(fig)
    # 4. Part 2: chi against w_eff on the fast rows against the control replays and the landed paper_q rows; the absorption series
    K = res["verdict2"].get("K")
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    for j, n in enumerate((500, 1000)):
        for q, col in ((0.0, "C0"), (0.1, "C1"), (0.25, "C2")):
            rid = f"planted{n}_paper_{qtag(q)}_nh{n}_s0_pilotrp" if q > 0 else f"planted{n}_paper_nh{n}_s0_pilotrp"
            s = ser["replays"].get(rid)
            if s:
                ax[0, j].plot(s["w"], s["chi"], "-", color=col, lw=1.0, alpha=0.6, label=f"sigma_q {q:g}: paper (clip 8e-3, K 1)")
            for rid2, p in ser["part2"].items():
                if rid2.startswith(f"planted{n}_fast{K}_{qtag(q)}_") and rid2.endswith("s0_pilot") and p["series"]:
                    ax[0, j].plot(p["series"]["w"], p["series"]["chi"], "--", color=col, lw=1.4, label=f"sigma_q {q:g}: fast K {K}")
                    if p["absorption"]:
                        ab = p["absorption"]; ax[1, j].plot(ab["step"], ab["h_bias"], "-", color=col, lw=1.2, label=f"sigma_q {q:g}: hidden, bias part"); ax[1, j].plot(ab["step"], ab["h_total"], "--", color=col, lw=0.9, label=f"sigma_q {q:g}: hidden, total"); ax[1, j].plot(ab["step"], ab["v_bias"], ":", color=col, lw=0.9, label=f"sigma_q {q:g}: visible, bias part")
            lid = f"planted{n}_paper_{qtag(q)}_nh{n}_s0_pilot"
            d = DISORDER_ROOT / "runs" / lid
            if q > 0 and (d / "metrics.csv").exists():
                M, cfg = C.load_run(d); fin = np.isfinite(M["absorb_h_bias"])
                ax[1, j].plot(M["step"][fin], M["absorb_h_bias"][fin], "-", color=col, lw=0.6, alpha=0.5, label=f"sigma_q {q:g}: paper K 1, bias part (landed)")
        ax[0, j].axvline(1.0, color="k", ls=":", lw=0.8); ax[0, j].set_yscale("log"); ax[0, j].set_xlabel("w_eff of u1"); ax[0, j].set_ylabel("chi along u1"); ax[0, j].set_title(f"N {n}: the fast arm (seed 0) against the paper arm", fontsize=9); ax[0, j].legend(fontsize=6); ax[0, j].set_xlim(0.5, 1.8)
        ax[1, j].set_xlabel("update"); ax[1, j].set_ylabel("absorbed fraction of the offsets"); ax[1, j].axhline(0, color="k", lw=0.5); ax[1, j].legend(fontsize=6); ax[1, j].set_title(f"N {n}: absorption on the fast arm", fontsize=9)
    fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_fast.png", dpi=120); plt.close(fig)
    # 5. the probe
    pr = jload(ROOT / "probe.json") if (ROOT / "probe.json").exists() else None
    if pr:
        fig, ax = plt.subplots(1, 1, figsize=(7, 4.5))
        for K_, v in pr["rows"].items():
            if v:
                ax.plot(v["series"]["step"], v["series"]["h_bias"], "-", label=f"K {K_}: hidden bias part (end {v['absorb_h_bias_end']:.2f})"); ax.plot(v["series"]["step"], v["series"]["h_total"], "--", color=ax.lines[-1].get_color(), lw=0.8)
        ax.axhline(0.5, color="k", ls=":", lw=0.8); ax.axvline(800, color="k", ls=":", lw=0.8); ax.set_xlabel("update"); ax.set_ylabel("absorbed fraction (solid bias, dashed total)"); ax.set_title(f"the probe at N 500, sigma_q 0.1: K chosen {pr.get('K')}", fontsize=9); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(ROOT / "figures" / "part2_probe.png", dpi=120); plt.close(fig)
    print("figures written")


def cmd_coord(a):
    d = dict(agent="clln_edges_rkm_mismatch2_agent",
             task="clln-edges E4 (task clln-e4-rkm-mismatch2): the connected reading of the comparator-mismatch rows and the bias-range arm on the binarized Kirchhoff machine; CPU only, single-thread torch, five lanes on logical cores 15, 16, 22, 23, 24, no GPU process",
             proc_pattern="e4_rkm_mismatch2.py", updated=utcnow(),
             using=dict(cpu_cores=0 if a.zero else int(a.cpu), gpu_procs=0, gpu_note="none: CPU only by the brief"),
             granted_to_peer=dict(cpu_cores=32 - (0 if a.zero else int(a.cpu)), gpu_procs=8, note="the brief's cores only (15, 16, 22, 23, 24); the theory scout holds 28-29, the dissipation scout 12, 13, 14, 4, 6, 7, 8, the effort 2 pool 0, 2, 3, 5 and the card, the release replica 9-11 and 25-27; no pace rule, the replica's pace logged only"),
             requests_to_peer=[], marginal_utility="DONE, no processes" if a.zero else "moderate: the RKM priority; rows costed in results/e4_rkm_disorder/bench.json")
    jdump(d, COORD); print("wrote", COORD)


def cmd_status(a):
    runs = rows_of(ROOT); n_live = len(list((ROOT / "runs").glob("*/log.txt"))) - len(runs)
    print(f"finished rows {len(runs)}, started-unfinished {n_live}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, default=1)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("data", "clipcheck", "declare", "schedule", "figures", "queue", "analyze", "status", "probe"):
        sub.add_parser(name)
    s = sub.add_parser("pilot"); s.add_argument("--shape", required=True, choices=list(D.SHAPES)); s.add_argument("--arm", required=True); s.add_argument("--steps", type=int)
    s.add_argument("--schedule", default=""); s.add_argument("--tag", default=""); s.add_argument("--seed", type=int, default=0); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("amend"); s.add_argument("--note", required=True); s.add_argument("--applies-to", required=True)
    s = sub.add_parser("run"); s.add_argument("--shape", required=True, choices=list(D.SHAPES)); s.add_argument("--arm", required=True)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--steps", type=int); s.add_argument("--every", type=int); s.add_argument("--tag", default="ft"); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("replay"); s.add_argument("--src-root", required=True, choices=["disorder", "bachtis"]); s.add_argument("--src", required=True); s.add_argument("--fresh", action="store_true")
    s = sub.add_parser("coord"); s.add_argument("--zero", action="store_true"); s.add_argument("--cpu", type=int, default=1)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    install()
    if a.cmd in ("pilot", "run", "schedule"):
        getattr(D, f"cmd_{a.cmd}")(a)
    else:
        globals()[f"cmd_{a.cmd}"](a)


if __name__ == "__main__":
    main()
