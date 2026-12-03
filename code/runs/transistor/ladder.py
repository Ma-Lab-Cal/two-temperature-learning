"""The size ladder of task e4-circuit-foundry: Part AU's machine at 64, 128 and 256 nodes (N_h / N_v = 3, 1/3 and 1), trained as the chain
(the circuit chain: probit on the conductance-normalized field, exact for the circuit's fields) with three comparator models:

  chain      ideal comparators (the latch as a sign function of its inputs at the strobe: what the SG13G2 latch is to 1e-3, section C);
  chainoff   every comparator with its frozen node-referred offset t_q (volts): the offsets of SG13G2 latch instances measured on ngspice
             (calib_sg13.py offsets; one draw per node from numpy default_rng([mm_seed, i]), hidden nodes first), or, with --off-rms, Gaussian
             draws of that rms;
  chaintrim  the same offsets after a static trim with a DAC of step --trim-lsb (node-referred): t_q - lsb * round(t_q / lsb);
  rbmt       the two-temperature model at the circuit's temperatures (e4-rkm-part3's 2T-RBM): the same chain with every node's gain frozen
             at its layer's mean gain at the init, sqrt(beta N_other) / <M>_0 (tau = sqrt(r) to the init's conductance spread), the same
             rule, stream and rate.

The chain estimator includes the offsets as the chain's static shifts (rkm_noneq.Chain.shift_*), so every reading is of the machine that
was trained. Rows: $E4CF_RESULTS/ladder/runs/<arm>_<shape>_s<seed>[_tag]/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(os.environ.get("E4CF_RESULTS", "results/e4cf"))
os.environ["CLLN_EDGES_RESULTS"] = str(RES)
sys.path.insert(0, str(HERE))
import phys_sg13 as PS  # noqa: E402

LADDER = {"16x48": (16, 48), "32x96": (32, 96), "64x192": (64, 192), "48x16": (48, 16), "96x32": (96, 32), "192x64": (192, 64),
          "32x32": (32, 32), "64x64": (64, 64), "128x128": (128, 128)}


def install():
    P = PS.install()
    P.SHAPES.update(LADDER)
    for k in LADDER:
        P.RATE_MULT.setdefault(k, 1.0); P.STEPS.setdefault(k, 4000)
    return P


P = install()
import torch  # noqa: E402
from clln_edges import rkm_noneq as Q  # noqa: E402


class LadderRow(P.Row):
    """Part AU's Row with frozen comparator offsets on the chain arm (t_q_h, t_q_v in volts; None = ideal)."""

    def __init__(self, *args, t_q=None, frozen=False, **kw):
        super().__init__(*args, **kw)
        self.t_q = t_q; self.frozen = frozen
        W0 = self.m.W.detach().double()
        self.M0_h = float((W0.abs().sum(0) + self.S["g_leak"]).mean()); self.M0_v = float((W0.abs().sum(1) + self.S["g_leak"]).mean())
        if t_q is not None:
            self.m.t_q_h = torch.as_tensor(t_q["h"], dtype=torch.float64); self.m.t_q_v = torch.as_tensor(t_q["v"], dtype=torch.float64)

    def _M(self, layer):
        W = self.m.W.detach().double()
        return (W.abs().sum(0) + self.m.b.abs() + self.S["g_leak"]) if layer == "h" else (W.abs().sum(1) + self.m.a.abs() + self.S["g_leak"])

    def hidden_step(self, s_v):
        if self.arm == "chain" and self.frozen:
            x = torch.as_tensor(s_v * self.half); z = self.m.relax_y(x) * (self._M("h") / self.M0_h)[None]
            y = self.m.binarize(z, self.n_v, self.gen, None, "h"); return (y / self.half).numpy(), None
        if self.arm == "chain" and self.t_q is not None:
            x = torch.as_tensor(s_v * self.half); y = self.m.binarize(self.m.relax_y(x), self.n_v, self.gen, self.m.t_q_h, "h"); return (y / self.half).numpy(), None
        return super().hidden_step(s_v)

    def visible_step(self, s_h):
        if self.arm == "chain" and self.frozen:
            y = torch.as_tensor(s_h * self.half); z = self.m.relax_x(y) * (self._M("v") / self.M0_v)[None]
            x = self.m.binarize(z, self.n_h, self.gen, None, "v"); return (x / self.half).numpy(), None
        if self.arm == "chain" and self.t_q is not None:
            y = torch.as_tensor(s_h * self.half); x = self.m.binarize(self.m.relax_x(y), self.n_h, self.gen, self.m.t_q_v, "v"); return (x / self.half).numpy(), None
        return super().visible_step(s_h)

    def chain_reading(self, W, U, V, k, n_chains, n_sweeps, seed_offset=0):
        if self.t_q is None and not self.frozen:
            return super().chain_reading(W, U, V, k, n_chains, n_sweeps, seed_offset)
        ch = P.comparison_chain(W, self.m.a.numpy(), self.m.b.numpy(), self.S)
        if self.frozen:
            gh0 = torch.full((self.n_h,), (self.S["beta"] * self.n_v) ** 0.5 / self.M0_h, dtype=torch.float64)
            gv0 = torch.full((self.n_v,), (self.S["beta"] * self.n_h) ** 0.5 / self.M0_v, dtype=torch.float64)
            ch.gain_h = lambda: gh0; ch.gain_v = lambda: gv0
        if self.t_q is not None:
            ch.shift_h = -torch.as_tensor(self.t_q["h"], dtype=torch.float64) / self.phys.sigma_t_h
            ch.shift_v = -torch.as_tensor(self.t_q["v"], dtype=torch.float64) / self.phys.sigma_t_v
        gen = torch.Generator().manual_seed(777 + self.seed + seed_offset)
        idx = self.rng.choice(self.spins.shape[0], n_chains, replace=True)
        v0 = torch.as_tensor(self.spins[idx], dtype=torch.float64)
        rec = Q.run_chain(ch, v0, n_sweeps, gen, dirs_v=torch.as_tensor(U[:, :k]), dirs_h=torch.as_tensor(V[:, :k]))
        return self.summarize(rec, n_sweeps // 4, k), idx

    def weff(self, U, k):
        if not self.frozen:
            return super().weff(U, k)
        ch = Q.ProbitChain(torch.as_tensor(self.W()), g_h=(self.S["beta"] * self.n_v) ** 0.5 / self.M0_h, g_v=(self.S["beta"] * self.n_h) ** 0.5 / self.M0_v)
        return [Q.effective_coupling_probit(ch, U[:, i]) for i in range(k)]

    def checkpoint(self, step):
        row = super().checkpoint(step)
        W = self.W(); Mh = np.abs(W).sum(0) + self.S["g_leak"]; Mv = np.abs(W).sum(1) + self.S["g_leak"]
        gh = np.sqrt(self.S["beta"] * self.n_v) / Mh; gv = np.sqrt(self.S["beta"] * self.n_h) / Mv
        U, Sv, Vt = np.linalg.svd(W, full_matrices=False)
        u, v = U[:, 0], Vt[0]
        # the temperatures from the conductance sums: T ~ 1 / gain; tau = T_v / T_h = mean gain_h / mean gain_v, and the same weighted by the mode
        row.update(tau_gain_mean=float(gh.mean() / gv.mean()), tau_gain_mode=float((gh * v ** 2).sum() / (gv * u ** 2).sum()),
                   gain_cv_h=float(gh.std() / gh.mean()), gain_cv_v=float(gv.std() / gv.mean()), M_min_h=float(Mh.min()), M_min_v=float(Mv.min()))
        return row


def offsets_from_calib(path, n_h, n_v, which):
    """Node-referred offsets of measured SG13G2 latch draws: the first n_h + n_v of the calibration file's list (hidden first)."""
    d = json.load(open(path)); v = np.asarray(d["node_referred_V"])
    k0 = {"a": 0, "b": n_h + n_v}[which]
    assert v.size >= k0 + n_h + n_v, f"{path} has {v.size} draws"
    return dict(h=v[k0:k0 + n_h], v=v[k0 + n_h:k0 + n_h + n_v])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="chain", choices=["chain", "chainoff", "chaintrim", "rbmt", "phys_ideal", "phys_latch"]); ap.add_argument("--shape", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int); ap.add_argument("--tag", default=""); ap.add_argument("--group", default="ladder")
    ap.add_argument("--beta", type=float, default=0.1); ap.add_argument("--rate-mult", type=float, default=1.0, help="times Part AU's rate at 1 V")
    ap.add_argument("--chi-every", type=int, default=25); ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--offsets", help="calibration json with node_referred_V"); ap.add_argument("--off-which", default="a")
    ap.add_argument("--off-rms", type=float, help="Gaussian node-referred offsets of this rms (V) instead of measured draws")
    ap.add_argument("--off-seed", type=int, default=99); ap.add_argument("--trim-lsb", type=float, default=0.004)
    a = ap.parse_args(argv)
    torch.set_num_threads(1)
    P.ROOT = RES / a.group; P.ROOT.mkdir(parents=True, exist_ok=True)
    S = dict(P.SETTING); S.update(beta=a.beta, chi_every=a.chi_every, every=a.every)
    n_v, n_h = P.SHAPES[a.shape]
    t_q = None
    if a.arm in ("chainoff", "chaintrim"):
        if a.off_rms is not None:
            rng = np.random.default_rng(a.off_seed); t_q = dict(h=rng.normal(0, a.off_rms, n_h), v=rng.normal(0, a.off_rms, n_v))
        else:
            t_q = offsets_from_calib(a.offsets, n_h, n_v, a.off_which)
        if a.arm == "chaintrim":
            t_q = {k: v - a.trim_lsb * np.round(v / a.trim_lsb) for k, v in t_q.items()}
    arm = "chain" if a.arm in ("chain", "chainoff", "chaintrim", "rbmt") else a.arm
    tag = a.tag or f"b{a.beta:g}_r{a.rate_mult:g}"
    if a.arm != arm:
        tag = f"{a.arm}_{tag}"                       # chain_<shape>_s<seed>_chainoff_...: the offset arms never share a directory with the ideal chain
    rid = P.run_id(arm, a.shape, a.seed, tag)
    d = P.ROOT / "runs" / rid
    if (d / "log.txt").exists() and "done " in open(d / "log.txt").read():
        print("exists", rid); return
    rm = a.rate_mult / S["v0"] ** 2
    r = LadderRow(arm, a.shape, a.seed, S, steps=a.steps, tag=tag, rate_mult=rm, t_q=t_q, frozen=(a.arm == "rbmt"))
    r.config.update(arm_requested=a.arm, beta=a.beta, rate_mult_vs_part_au_1V=a.rate_mult, offsets=a.offsets, off_rms=a.off_rms, trim_lsb=a.trim_lsb if a.arm == "chaintrim" else None,
                    t_q_h_rms_V=float(np.std(t_q["h"])) if t_q else 0.0, t_q_v_rms_V=float(np.std(t_q["v"])) if t_q else 0.0,
                    t_q_h_over_sigma_t=float(np.std(t_q["h"]) / r.phys.sigma_t_h) if t_q else 0.0, t_q_v_over_sigma_t=float(np.std(t_q["v"]) / r.phys.sigma_t_v) if t_q else 0.0)
    if t_q:
        np.savez(r.dir / "t_q.npz", h=t_q["h"], v=t_q["v"])
    P.jdump(r.config, r.dir / "config.json")
    r.train()


if __name__ == "__main__":
    main()
