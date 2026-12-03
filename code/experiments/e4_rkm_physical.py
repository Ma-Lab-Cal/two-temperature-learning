"""Task clln-e4-rkm-physical: the binarized Kirchhoff machine on ngspice, trained through its first transition (RESEARCH_PLAN.md 13.1, the RKM thread).

The machine (Part N's definition, clln_edges/rkm.py): a twin resistor network of N_v visible and N_h hidden spins, every spin a complementary node
pair (V+, V-) at the levels 0 and v0, a coupling w_ij realized as two identical conductances |w_ij| joining (x_i+, y_j+) and (x_i-, y_j-) for a
positive sign and crossed for a negative one; the binarized free phase: the clamped layer's pairs are driven by voltage sources, the free layer's
nodes relax through the resistors (the KCL solution of every free node is the conductance-weighted average of the nodes it is tied to, which IS the
chain's field (x W)_j / M_j) and every free node is compared with a Gaussian threshold v0/2 + t, t ~ N(0, sigma_t^2), sigma_t = (v0/2) / sqrt(beta N_other).

What is physical here, and what is not (Part 3 of the report states it with numbers):
  the network:    an ngspice netlist of resistors (one per twin edge), node capacitances C_node to ground, the clamped layer as PWL voltage sources that
                  step through the minibatch rows and the persistent free chains one clock cycle each; the free nodes settle through the resistors.
  the comparator: `latch`: Part O's StrongARM latch (PTM 65 nm BSIM4 cards at 1 V, 11 transistors plus two output inverters) clocked at f_clk, one per
                  free node; `ideal`: the sign of the same two latch inputs sampled at the clock edge (a behavioural comparator calibrated on the latch:
                  the calibration row measures the latch's decision against that sign).
  the level shift: the nMOS-input latch does not decide below about 0.35 V of common mode (measured: pilots/), while the free node spans [0, v0] and
                  the threshold noise reaches far outside it, so every free + node feeds a resistive divider to vdd (tap = r V+ + (1 - r) vdd, r = 1/4;
                  the twin - node's divider to ground) whose total resistance IS the machine's leak 1 / g_leak, and the threshold source v0/2 + t feeds
                  an identical divider to the same tap level; the latch compares the two taps, dv = r (z - t). A symmetric source impedance on both
                  inputs is load-bearing: with the reference as a bare source the latch's kickback is one-sided and 30 percent of its decisions
                  disagree with the sign of its own inputs (pilots/). The leak to vdd instead of the mid rail shifts every free node by
                  g_leak (v0/2) / M_j (about 2.5 mV against sigma_t 0.23 to 0.40 V); the comparison chain carries it exactly as a static field
                  (rkm_noneq.Chain.field_h = g_leak v0 in the chain's +-1 units).
  the noise:      the threshold t is ngspice's own TRRANDOM source (a Gaussian held for one clock period, seeded per transient with `rndseed`), inside the
                  circuit; the chain draws its thresholds from torch. The two cannot be matched spin for spin, so the walks are compared statistically.
  the relay:      the latch's decision is read from its outputs at the end of the evaluation phase and written by the lane into the next half step's
                  sources (the SR latch that would hold it on a chip is not simulated); the contrastive rule and the clip are computed by the lane from
                  the +-v0/2 states exactly as the chain's rows compute them (rkm.TwinRKM.pair_stats_from_samples, apply), the biases frozen at zero.

Why the biases are frozen and beta is 0.2 (declared.json): at the brief's shapes the thread's beta 0.1 cannot order at all (the circuit's round-trip gain
along a uniform mode is bounded by (2/pi) beta sqrt(N_v N_h) = 0.88 at (24, 8)), and with trainable biases at any beta the visible biases reach the
8e-3 S clip within about 600 updates at the sized rate and absorb the mean mode, after which no susceptibility rises (pilots/chain_pilot2.log); with the
biases frozen (the thread's bias-frozen control arm) and beta 0.2 (the random init's bulk edge 0.78 to 0.84 under 1, the uniform-mode bound 1.76 above
it) the chain's w_eff crosses 1 within 600 to 900 updates and its susceptibilities double (pilots/chain_pilot4.log).

Commands: data, bench, declare, amend, calib (Part 1), run --arm {phys_ideal, phys_latch, chain, dressed} --shape --seed, lane, part3, analyze, figures,
coord, status. Rows live under results/e4_rkm_physical/runs/<id>/ (config.json, metrics.csv, W_steps.npz, phys_chi.json, log.txt). CPU only, one
single-thread ngspice process per lane (cores 2 and 5).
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
from clln_edges import rkm_noneq as Q  # noqa: E402
from clln_edges.cells.spice_specs import bsim4_card, pmos65_card  # noqa: E402
from clln_edges.paths import results_dir  # noqa: E402
from experiments import e4_rkm as base  # noqa: E402
from experiments.e4_rkm_collapse import connected_moments, run_tran_vectors  # noqa: E402

EXP = "e4_rkm_physical"
ROOT = results_dir(EXP)
COORD = Path("coord/clln_edges_rkm_physical_agent.json")
utcnow, jdump, jload = base.utcnow, base.jdump, base.jload
RATE1 = 1.2750000000000002e-05          # the collapse scout's sized rate of the circuit (results/e4_rkm_collapse/rates.json)
SHAPES = {"24x8": (24, 8), "8x24": (8, 24), "16x16": (16, 16)}
RATE_MULT = {"24x8": 1.0, "8x24": 2.0, "16x16": 1.0}
STEPS = {"24x8": 3000, "8x24": 3000, "16x16": 3000}
ARMS = ("phys_ideal", "phys_latch", "chain", "dressed")
SETTING = dict(
    v0=1.0, sigma0=1e-3, g_leak=1e-4, beta=0.2, batch=64, k_pcd=1, chi_chains=128, chi_sweeps=300, every=25, chi_every=50, phys_chi_every=200,
    latch_chi_every=500, latch_chi_chains=32, latch_chi_sweeps=100, freeze_bias=True, w_max=8e-3,
    r_att=0.25, f_clk=2.5e9, c_node=50e-15, c_load=10e-15, wn=1e-6, wp=2e-6, l=65e-9, tstep=10e-12,
    opts="gmin=1e-12 abstol=1e-12 vntol=1e-6 reltol=1e-3", opts_fine="gmin=1e-12 abstol=1e-13 vntol=1e-7 reltol=1e-4", strobe=0.48, read=0.98,
    bank_max=24, r_supply=1.0, c_supply=10e-12, data=dict(c=(0.6, 0.5, 0.35, 0.25), noise=0.6, n_samples=10000, seed=0),
)


def log(path, msg):
    line = f"{utcnow()} {msg}"
    print(line, flush=True)
    with open(path, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------------------------------------------------
def get_data(n_v, S=SETTING):
    p = ROOT / "data" / f"planted{n_v}.npz"
    if not p.exists():
        d = S["data"]
        D = rkm.PlantedData(n_v=n_v, c=tuple(d["c"]), noise=d["noise"], n_samples=d["n_samples"], seed=d["seed"]).generate()
        p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, spins=D["spins"], xi=D["xi"], c=D["c"])
    D = dict(np.load(p)); D.update(rkm.data_modes(D["spins"]))
    return D


# ---------------------------------------------------------------------------------------------------------------------
# the netlist of one half step
# ---------------------------------------------------------------------------------------------------------------------
def half_step_netlist(W, bias_free, rows01, sigma_t, seed, S=SETTING, latch=True, sym_ref=True, c_tap=0.0, opts=None, mismatch=None, save_extra=()):
    """One transient of one half step: W (N_clamped, N_free) oriented so that the FREE layer is the second index (pass W for a hidden half step, W.T for a
    visible one), bias_free (N_free) the free layer's bias conductances (pairs of edges to the rails; zero = absent), rows01 (cycles, N_clamped) the
    clamped layer's states in {0, 1} (the + node at rows01 v0, the - node at (1 - rows01) v0), one clock cycle per row. Every free + node fp_j feeds the
    divider RA (fp -> tp) and RB (tp -> vdd) with RA + RB = 1 / g_leak and RB / (RA + RB) = r_att; the - node fn_j the mirror divider to ground; the
    threshold source thr_j = v0/2 + t_j (TRRANDOM, one Gaussian sample per cycle) feeds an identical divider to ref_j. The latch (Part O's StrongARM, its
    own supply VDDC so that its energy is read apart from the dividers') compares tp_j with ref_j; `mismatch` (N_free, 2) threshold offsets in volts on the
    input pair (BSIM4 delvto) for the mismatch rows. Returns (netlist, saved vector names)."""
    Wm = np.asarray(W, dtype=float); n_c, n_f = Wm.shape; n_cyc = rows01.shape[0]
    v0, g_leak, r, T = S["v0"], S["g_leak"], S["r_att"], 1.0 / S["f_clk"]
    opts = opts or S["opts"]
    cards = bsim4_card() + "\n" + pmos65_card()
    L = [".title rkm_half_step", cards, f"VDD vdd 0 {v0}", f"VDDC vddc0 0 {v0}", f"RDDC vddc0 vddc {S['r_supply']:g}", f"CDDC vddc 0 {S['c_supply']:g}", f"VCLK clk 0 PULSE(0 {v0} {0.5 * T:.6g} 20p 20p {0.5 * T - 20e-12:.6g} {T:.6g})",
         f".options {opts} rndseed={int(seed)}"]
    for i in range(n_c):
        pts = []
        for c in range(n_cyc):
            pts += [f"{c * T:.6g} {rows01[c, i] * v0:.9g}", f"{(c + 1) * T - 30e-12:.6g} {rows01[c, i] * v0:.9g}"]
        L.append(f"VCP{i} cp{i} 0 PWL({' '.join(pts)})")
        pts = []
        for c in range(n_cyc):
            pts += [f"{c * T:.6g} {(1 - rows01[c, i]) * v0:.9g}", f"{(c + 1) * T - 30e-12:.6g} {(1 - rows01[c, i]) * v0:.9g}"]
        L.append(f"VCN{i} cn{i} 0 PWL({' '.join(pts)})")
    Rt = 1.0 / g_leak
    for j in range(n_f):
        for i in range(n_c):
            w = Wm[i, j]
            if w == 0:
                continue
            R = 1.0 / abs(w)
            if w > 0:
                L.append(f"RP{i}_{j} cp{i} fp{j} {R:.12g}"); L.append(f"RN{i}_{j} cn{i} fn{j} {R:.12g}")
            else:
                L.append(f"RP{i}_{j} cp{i} fn{j} {R:.12g}"); L.append(f"RN{i}_{j} cn{i} fp{j} {R:.12g}")
        bb = float(bias_free[j]) if bias_free is not None else 0.0
        if bb != 0:
            Rb = 1.0 / abs(bb)
            if bb > 0:
                L.append(f"RBP{j} vdd fp{j} {Rb:.12g}"); L.append(f"RBM{j} 0 fn{j} {Rb:.12g}")
            else:
                L.append(f"RBP{j} 0 fp{j} {Rb:.12g}"); L.append(f"RBM{j} vdd fn{j} {Rb:.12g}")
        L.append(f"RA{j} fp{j} tp{j} {Rt * (1 - r):.12g}"); L.append(f"RB{j} tp{j} vdd {Rt * r:.12g}")
        L.append(f"RAN{j} fn{j} tn{j} {Rt * (1 - r):.12g}"); L.append(f"RBN{j} tn{j} 0 {Rt * r:.12g}")
        L.append(f"CP{j} fp{j} 0 {S['c_node']:g}"); L.append(f"CN{j} fn{j} 0 {S['c_node']:g}")
        if sym_ref:
            L.append(f"VT{j} thr{j} 0 dc {v0 / 2:.9g} TRRANDOM(2 {T:.6g} 0 {sigma_t:.9g})")
            L.append(f"RRA{j} thr{j} ref{j} {Rt * (1 - r):.12g}"); L.append(f"RRB{j} ref{j} vdd {Rt * r:.12g}")
        else:
            L.append(f"VT{j} thr{j} 0 dc {v0 / 2:.9g} TRRANDOM(2 {T:.6g} 0 {sigma_t:.9g})")
            L.append(f"ER{j} ref{j} 0 value={{{(1 - r) * v0:.9g} + {r:.9g} * v(thr{j})}}")
        if c_tap > 0:
            L.append(f"CT{j} tp{j} 0 {c_tap:g}"); L.append(f"CR{j} ref{j} 0 {c_tap:g}")
        if latch:
            wn, wp, l = S["wn"], S["wp"], S["l"]
            dv1 = f" delvto={mismatch[j][0]:.6g}" if mismatch is not None else ""
            dv2 = f" delvto={mismatch[j][1]:.6g}" if mismatch is not None else ""
            dn = lambda name, d, g, s, extra="": f"M{name}_{j} {d} {g} {s} 0 NMOS_65 l={l:g} w={wn:g}{extra}"
            dp = lambda name, d, g, s: f"M{name}_{j} {d} {g} {s} vddc PMOS_65 l={l:g} w={wp:g}"
            L += [dn("0", f"tail{j}", "clk", "0"), dn("1", f"p{j}", f"tp{j}", f"tail{j}", dv1), dn("2", f"q{j}", f"ref{j}", f"tail{j}", dv2),
                  dn("3", f"outn{j}", f"outp{j}", f"p{j}"), dn("4", f"outp{j}", f"outn{j}", f"q{j}"),
                  dp("5", f"outn{j}", f"outp{j}", "vddc"), dp("6", f"outp{j}", f"outn{j}", "vddc"), dp("7", f"outn{j}", "clk", "vddc"), dp("8", f"outp{j}", "clk", "vddc"),
                  dp("9", f"p{j}", "clk", "vddc"), dp("10", f"q{j}", "clk", "vddc"),
                  dn("11", f"yn{j}", f"outp{j}", "0"), dp("12", f"yn{j}", f"outp{j}", "vddc"), dn("13", f"yp{j}", f"outn{j}", "0"), dp("14", f"yp{j}", f"outn{j}", "vddc"),
                  f"CLP{j} yp{j} 0 {S['c_load']:g}", f"CLN{j} yn{j} 0 {S['c_load']:g}"]
    save = [f"v(fp{j})" for j in range(n_f)] + [f"v(tp{j})" for j in range(n_f)] + [f"v(ref{j})" for j in range(n_f)] + [f"v(thr{j})" for j in range(n_f)]
    save += [f"i(vcp{i})" for i in range(n_c)] + [f"i(vcn{i})" for i in range(n_c)] + ["i(vdd)", "i(vddc)"]
    if latch:
        save += [f"v(yp{j})" for j in range(n_f)] + [f"v(yn{j})" for j in range(n_f)]
    save += list(save_extra)
    L.append(".save " + " ".join(save)); L.append(f".tran {S['tstep']:g} {n_cyc * T:.6g}"); L.append(".end")
    return "\n".join(L), save


def save_names(n_f, n_c, latch):
    save = [f"v(fp{j})" for j in range(n_f)] + [f"v(tp{j})" for j in range(n_f)] + [f"v(ref{j})" for j in range(n_f)] + [f"v(thr{j})" for j in range(n_f)]
    save += [f"i(vcp{i})" for i in range(n_c)] + [f"i(vcn{i})" for i in range(n_c)] + ["i(vdd)", "i(vddc)"]
    if latch:
        save += [f"v(yp{j})" for j in range(n_f)] + [f"v(yn{j})" for j in range(n_f)]
    return save


def read_half_step(r, save, n_c, n_f, n_cyc, rows01, latch, S=SETTING):
    """The per-cycle readings of a half-step transient: the free node voltages z (V, centered) and the threshold samples t at the strobe (just before the
    clock's evaluation edge), the latch inputs' difference dv = tp - ref, the decisions (latch: sign(yp - yn) at the end of the evaluation; ideal:
    sign(dv) at the strobe), the energies per cycle (the clamped layer's sources, the divider supply VDD, the comparator supply VDDC) in joules."""
    tm = r["time"]; T = 1.0 / S["f_clk"]; v0 = S["v0"]
    ks = np.searchsorted(tm, (np.arange(n_cyc) + S["strobe"]) * T); ks = np.clip(ks, 0, tm.size - 1)
    kr = np.searchsorted(tm, (np.arange(n_cyc) + S["read"]) * T); kr = np.clip(kr, 0, tm.size - 1)
    fp = np.stack([r[f"v(fp{j})"] for j in range(n_f)], 1); tp = np.stack([r[f"v(tp{j})"] for j in range(n_f)], 1)
    ref = np.stack([r[f"v(ref{j})"] for j in range(n_f)], 1); thr = np.stack([r[f"v(thr{j})"] for j in range(n_f)], 1)
    z = fp[ks] - v0 / 2; t = thr[ks] - v0 / 2; dv = tp[ks] - ref[ks]
    if latch:
        yp = np.stack([r[f"v(yp{j})"] for j in range(n_f)], 1); yn = np.stack([r[f"v(yn{j})"] for j in range(n_f)], 1)
        d = yp[kr] - yn[kr]; dec = np.where(d > 1e-3, 1.0, np.where(d < -1e-3, -1.0, 0.0))
    else:
        dec = np.where(dv >= 0, 1.0, -1.0)
    # energies per cycle: the sources deliver P = V (-i) (ngspice's branch current flows into the + terminal)
    p_cl = np.zeros(tm.size)
    for i in range(n_c):
        vp = np.interp(tm, np.repeat(np.arange(n_cyc + 1) * T, 2)[1:-1], np.repeat(rows01[:, i] * v0, 2))
        p_cl += vp * (-r[f"i(vcp{i})"]) + (v0 - vp) * (-r[f"i(vcn{i})"])
    p_vdd = v0 * (-r["i(vdd)"]); p_vddc = v0 * (-r["i(vddc)"])
    bounds = np.searchsorted(tm, np.arange(n_cyc + 1) * T); bounds[-1] = tm.size - 1
    def per_cycle(p):
        return np.array([np.trapz(p[a:b + 1], tm[a:b + 1]) for a, b in zip(bounds[:-1], bounds[1:])])
    return dict(z=z, t=t, dv=dv, dec=dec, E_clamped=per_cycle(p_cl), E_vdd=per_cycle(p_vdd), E_vddc=per_cycle(p_vddc), undecided=int((dec == 0).sum()))


# ---------------------------------------------------------------------------------------------------------------------
# the physical machine
# ---------------------------------------------------------------------------------------------------------------------
class PhysicalRKM:
    """The twin network on ngspice with the chain's W (siemens), the comparators of kind `comparator` ("latch" | "ideal"), the threshold noise of the
    paper's model realized by TRRANDOM sources; `half_step` runs one transient per bank of at most bank_max free nodes."""

    def __init__(self, n_v, n_h, seed, S=SETTING, comparator="ideal", mismatch=None):
        self.n_v, self.n_h, self.seed, self.S, self.comparator = n_v, n_h, seed, S, comparator
        cfg = rkm.RKMConfig(n_v=n_v, n_h=n_h, law="linear", form="binarized", v0=S["v0"], temperature=base.temperature_of(n_v, S["sigma0"], S["g_leak"], 0.5, S["v0"]),
                            beta_paper=S["beta"], g_leak=S["g_leak"], sigma0=S["sigma0"], grid=601, y_margin=1.0, seed=seed)
        self.m = rkm.TwinRKM(cfg, rkm.LinearLaw())          # the same init W as the chain row of this seed; the rule's bookkeeping
        self.half = 0.5 * S["v0"]
        self.sigma_t_h = self.m.sigma_t(n_v, "h"); self.sigma_t_v = self.m.sigma_t(n_h, "v")
        self.rnd = 100000 * (seed + 1)
        self.mismatch = mismatch                            # dict(h=(N_h, 2), v=(N_v, 2)) threshold offsets (V) or None
        self.stats = dict(n_transients=0, seconds=0.0, cycles=0, decisions=0, undecided=0, settle_err_max=0.0)

    def W(self):
        return self.m.W.detach().cpu().numpy()

    def transient(self, Wb, bias_b, rows01, sigma_t, seed, latch, mm):
        """One bank transient with the abort guard: a transient that ngspice aborts ("timestep too small") is retried with the alternate option set at
        the same seed (the TRRANDOM sequence is the seed's, not the step's), then with the seed shifted by 1000 (counted in stats)."""
        S = self.S; T = 1.0 / S["f_clk"]; n_cyc = rows01.shape[0]
        trials = [(S["opts"], S["tstep"], seed), (S["opts_fine"], 2e-12, seed), (S["opts"], S["tstep"], seed + 1000), (S["opts_fine"], 2e-12, seed + 1000)]
        for k, (opts, ts, sd) in enumerate(trials):
            S2 = dict(S); S2["opts"] = opts; S2["tstep"] = ts
            net, save = half_step_netlist(Wb, bias_b, rows01, sigma_t, sd, S2, latch=latch, mismatch=mm)
            t0 = time.perf_counter(); r = run_tran_vectors(net, save); dt = time.perf_counter() - t0
            if r["time"][-1] >= (n_cyc - 0.02) * T:
                if k:
                    self.stats["retries"] = self.stats.get("retries", 0) + k
                return r, dt
            self.stats["aborts"] = self.stats.get("aborts", 0) + 1
            print(f"transient aborted at {r['time'][-1] * 1e9:.3f} ns of {n_cyc * T * 1e9:.1f} (trial {k}, seed {sd}); retrying", flush=True)
        raise RuntimeError("transient aborted on every retry")

    def field(self, s_clamped, free_is_hidden):
        """The chain's field of the free layer with the physical leak to the rail: z = (s W / 2 + g_leak v0 / 2) / M (volts, centered)."""
        W = self.W(); Wm = W if free_is_hidden else W.T
        bias = (self.m.b if free_is_hidden else self.m.a).detach().cpu().numpy()
        M = np.abs(Wm).sum(0) + np.abs(bias) + self.S["g_leak"]
        return (self.half * (s_clamped @ Wm) + bias * self.half + self.S["g_leak"] * self.half) / M[None]

    def half_step(self, s_clamped, free_is_hidden, comparator=None):
        """s_clamped (cycles, N_clamped) in +-1 -> dict(dec (cycles, N_free) +-1, z, t, dv (V), energies per cycle, settle_err): the physical half step."""
        comparator = comparator or self.comparator; S = self.S
        W = self.W(); Wm = W if free_is_hidden else W.T
        bias = (self.m.b if free_is_hidden else self.m.a).detach().cpu().numpy()
        sigma_t = self.sigma_t_h if free_is_hidden else self.sigma_t_v
        mm = None if self.mismatch is None else self.mismatch["h" if free_is_hidden else "v"]
        n_cyc, n_c = s_clamped.shape; n_f = Wm.shape[1]
        rows01 = (np.asarray(s_clamped) > 0).astype(float)
        out = dict(dec=np.zeros((n_cyc, n_f)), z=np.zeros((n_cyc, n_f)), t=np.zeros((n_cyc, n_f)), dv=np.zeros((n_cyc, n_f)),
                   E_clamped=np.zeros(n_cyc), E_vdd=np.zeros(n_cyc), E_vddc=np.zeros(n_cyc), seconds=0.0)
        for j0 in range(0, n_f, S["bank_max"]):
            js = list(range(j0, min(n_f, j0 + S["bank_max"])))
            self.rnd += 1
            r, dt = self.transient(Wm[:, js], bias[js], rows01, sigma_t, self.rnd, comparator == "latch", None if mm is None else mm[js])
            rd = read_half_step(r, save_names(len(js), n_c, comparator == "latch"), n_c, len(js), n_cyc, rows01, comparator == "latch", S)
            for k in ("dec", "z", "t", "dv"):
                out[k][:, js] = rd[k]
            for k in ("E_clamped", "E_vdd", "E_vddc"):
                out[k] += rd[k]
            out["seconds"] += dt
            self.stats["n_transients"] += 1; self.stats["seconds"] += dt; self.stats["cycles"] += n_cyc; self.stats["decisions"] += n_cyc * len(js); self.stats["undecided"] += rd["undecided"]
        zc = self.field(np.asarray(s_clamped, dtype=float), free_is_hidden)
        out["settle_err"] = float(np.abs(out["z"] - zc).max()); self.stats["settle_err_max"] = max(self.stats["settle_err_max"], out["settle_err"])
        out["dec"] = np.where(out["dec"] == 0, np.where(out["dv"] >= 0, 1.0, -1.0), out["dec"])     # an undecided latch (never seen) falls back to the sign
        return out


def comparison_chain(W, a, b, S=SETTING):
    """The chain that models the physical machine: CircuitChain on the same W with the leak's rail offset as a static field on both layers."""
    ch = Q.CircuitChain(torch.as_tensor(W, dtype=torch.float64), torch.as_tensor(a, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64), beta=S["beta"], g_leak=S["g_leak"])
    ch.field_h = torch.full((W.shape[1],), S["g_leak"] * S["v0"], dtype=torch.float64)
    ch.field_v = torch.full((W.shape[0],), S["g_leak"] * S["v0"], dtype=torch.float64)
    return ch


def heat_terms(ch, z, s_old, s_new, layer, sigma_t, clamped, free_is_hidden):
    """The chain's per-sweep bookkeeping (rkm_noneq.run_chain) evaluated on the PHYSICAL fields and decisions: the link argument a = z / sigma_t,
    sig = (1/2) sum (s' - s) L(a), lin = (1/2) L1 sum (s' - s) a, dE = -(F . ds) with F the pre-gain field 2 z M (W units), the flip fraction."""
    a = torch.as_tensor(z / sigma_t, dtype=torch.float64)
    _, L = ch.p_and_L(a); L = L.numpy()
    ds = s_new - s_old
    M = (ch.M_h() if layer == "h" else ch.M_v()).numpy()
    F = 2.0 * z * M[None]
    return dict(sig=0.5 * (ds * L).sum(1), lin=0.5 * ch.L1 * (ds * (z / sigma_t)).sum(1), dE=-(F * ds).sum(1), flip=(ds != 0).mean(1))


# ---------------------------------------------------------------------------------------------------------------------
# rows
# ---------------------------------------------------------------------------------------------------------------------
def run_id(arm, shape, seed, tag=""):
    return f"{arm}_{shape}_s{seed}{('_' + tag) if tag else ''}"


class Row:
    """One training row: arm phys_ideal | phys_latch (the physical machine), chain (the thread's binarized chain, rkm.TwinRKM), dressed (the dressed
    one-temperature machine's walk on the matched RBM, experiments/e4_rkm_dressed_dynamics.DressedSampler). Every arm takes the same init W (TwinRKM's
    draw at the seed), the same minibatch stream (numpy default_rng(seed), consumed in the same order) and the same rate; the biases are frozen."""

    def __init__(self, arm, shape, seed, S=None, steps=None, tag="", rate_mult=None):
        self.S = S = dict(S or SETTING); self.arm, self.shape, self.seed, self.tag = arm, shape, seed, tag
        self.n_v, self.n_h = SHAPES[shape]; n_v, n_h = self.n_v, self.n_h
        self.steps = steps or STEPS[shape]; self.rate = RATE1 * (rate_mult if rate_mult is not None else RATE_MULT[shape])
        self.id = run_id(arm, shape, seed, tag); self.dir = ROOT / "runs" / self.id; self.dir.mkdir(parents=True, exist_ok=True)
        D = get_data(n_v, S); self.D = D
        mean_dir = D["mean"] / np.linalg.norm(D["mean"]); self.modes = np.concatenate([mean_dir[:, None], D["cov_modes"][:, :4]], 1)
        self.spins = D["spins"].astype(np.float64)
        self.rng = np.random.default_rng(seed); self.gen = torch.Generator().manual_seed(1000 + seed)
        self.half = 0.5 * S["v0"]
        self.phys = PhysicalRKM(n_v, n_h, seed, S, comparator="latch" if arm == "phys_latch" else "ideal")
        self.m = self.phys.m                                 # the TwinRKM (W, a, b): the chain arm trains it directly
        if arm == "dressed":
            from experiments.e4_rkm_dressed_dynamics import DressedSampler
            self.prb = rkm.ProbitRBM(n_v, n_h, S["sigma0"], seed, S["beta"], dtype=torch.float64)
            assert torch.allclose(self.prb.W, self.m.W)
            self.sampler = DressedSampler(self.prb, "A")
        self.W_init = self.W().copy()
        idx = self.rng.choice(self.spins.shape[0], S["batch"], replace=True)
        self.x_free = self.spins[idx].copy(); self.y_free = None
        self.metrics = []; self.W_steps = []; self.W_step_ids = []; self.phys_chi = []
        self.t0 = time.time()
        self.config = dict(id=self.id, arm=arm, shape=shape, n_v=n_v, n_h=n_h, seed=seed, steps=self.steps, rate=self.rate, rate_mult=self.rate / RATE1, setting=S, tag=tag,
                           sigma_t_h_V=self.phys.sigma_t_h, sigma_t_v_V=self.phys.sigma_t_v, comparator=self.phys.comparator, bias_frozen=True)
        jdump(self.config, self.dir / "config.json")

    def W(self):
        return (self.prb.W if self.arm == "dressed" else self.m.W).detach().cpu().numpy()

    # ----- half steps of the arms --------------------------------------------------------------------------------------
    def hidden_step(self, s_v):
        """s_v (rows, N_v) +-1 -> s_h (rows, N_h) +-1 and the physical readings (None for the chain arms)."""
        if self.arm in ("phys_ideal", "phys_latch"):
            o = self.phys.half_step(s_v, True); return o["dec"], o
        if self.arm == "chain":
            x = torch.as_tensor(s_v * self.half); y = self.m.binarize(self.m.relax_y(x), self.n_v, self.gen, None, "h"); return (y / self.half).numpy(), None
        x = torch.as_tensor(s_v, dtype=torch.float64); return self.prb.sample_h(x, self.gen).numpy(), None

    def visible_step(self, s_h):
        if self.arm in ("phys_ideal", "phys_latch"):
            o = self.phys.half_step(s_h, False); return o["dec"], o
        if self.arm == "chain":
            y = torch.as_tensor(s_h * self.half); x = self.m.binarize(self.m.relax_x(y), self.n_h, self.gen, None, "v"); return (x / self.half).numpy(), None
        raise RuntimeError("the dressed arm's free phase is the sampler's")

    # ----- the update --------------------------------------------------------------------------------------------------
    def update(self):
        S = self.S; B = S["batch"]
        xb = self.spins[self.rng.choice(self.spins.shape[0], B, replace=False)]
        if self.arm == "dressed":
            xt = torch.as_tensor(xb, dtype=torch.float64); yd = self.prb.sample_h(xt, self.gen)
            xf = torch.as_tensor(self.x_free, dtype=torch.float64); yf0 = None if self.y_free is None else torch.as_tensor(self.y_free, dtype=torch.float64)
            xf, yf = self.sampler.gibbs(xf, yf0, S["k_pcd"], self.gen)
            dW = 0.5 * self.rate * (xt.T @ yd / B - xf.T @ yf / B)
            self.prb.apply(dW, torch.zeros_like(self.prb.a), torch.zeros_like(self.prb.b), w_max=S["w_max"])
            self.x_free, self.y_free = xf.numpy(), yf.numpy(); return
        if self.arm == "chain":
            yd, _ = self.hidden_step(xb)                      # the data hidden state is drawn before the free sweep (the thread's order)
            yf, _ = self.hidden_step(self.x_free); xf, _ = self.visible_step(yf)
        else:
            s_h, o = self.hidden_step(np.concatenate([xb, self.x_free], 0))      # one transient: the minibatch rows then the free chains
            yd, yf = s_h[:B], s_h[B:]
            xf, o2 = self.visible_step(yf)
            self._train_energy(o, o2, yf, xf)
        sd = self.m.pair_stats_from_samples(torch.as_tensor(xb * self.half), torch.as_tensor(yd * self.half))
        sf = self.m.pair_stats_from_samples(torch.as_tensor(xf * self.half), torch.as_tensor(yf * self.half))
        s = self.m.sgn(self.m.W)
        self.m.apply(-self.rate * s * (sd["d2"] - sf["d2"]), torch.zeros_like(self.m.a), torch.zeros_like(self.m.b), w_max=S["w_max"])
        self.x_free, self.y_free = xf, yf

    def _train_energy(self, o, o2, yf, xf):
        """The training sweeps' own readings (the chip's view: the flip counter and the comparator inputs of the free chains, accumulated between
        checkpoints): the free hidden half step's rows are the second half of the hidden transient."""
        B = self.S["batch"]
        ch = comparison_chain(self.W(), self.m.a.numpy(), self.m.b.numpy(), self.S)
        y_old = self.y_free if self.y_free is not None else yf
        th = heat_terms(ch, o["z"][B:], y_old, yf, "h", self.phys.sigma_t_h, None, True)
        tv = heat_terms(ch, o2["z"], self.x_free, xf, "v", self.phys.sigma_t_v, None, False)
        acc = self._acc if hasattr(self, "_acc") else None
        if acc is None:
            acc = self._acc = dict(n=0, sig=0.0, lin=0.0, flips=0.0, E_clamped=0.0, E_vdd=0.0, E_vddc=0.0, settle=0.0, seconds=0.0, undecided=0)
        acc["n"] += 1; acc["sig"] += float(th["sig"].mean() + tv["sig"].mean()); acc["lin"] += float(th["lin"].mean() + tv["lin"].mean())
        acc["flips"] += float(th["flip"].mean() * self.n_h + tv["flip"].mean() * self.n_v)
        acc["E_clamped"] += float(o["E_clamped"][B:].mean() + o2["E_clamped"].mean()); acc["E_vdd"] += float(o["E_vdd"][B:].mean() + o2["E_vdd"].mean())
        acc["E_vddc"] += float(o["E_vddc"][B:].mean() + o2["E_vddc"].mean()); acc["settle"] = max(acc["settle"], o["settle_err"], o2["settle_err"])
        acc["seconds"] += o["seconds"] + o2["seconds"]

    # ----- the estimators at a checkpoint ----------------------------------------------------------------------------------
    def chain_reading(self, W, U, V, k, n_chains, n_sweeps, seed_offset=0):
        """The thread's estimator on the given W: 128 persistent chains from data rows, 300 sweeps, burn n/4, through rkm_noneq.run_chain on the
        comparison chain (the field included); the projections, the connected moments, the entropy production, the flips."""
        ch = comparison_chain(W, self.m.a.numpy(), self.m.b.numpy(), self.S)
        gen = torch.Generator().manual_seed(777 + self.seed + seed_offset)
        idx = self.rng.choice(self.spins.shape[0], n_chains, replace=True)
        v0 = torch.as_tensor(self.spins[idx], dtype=torch.float64)
        rec = Q.run_chain(ch, v0, n_sweeps, gen, dirs_v=torch.as_tensor(U[:, :k]), dirs_h=torch.as_tensor(V[:, :k]))
        return self.summarize(rec, n_sweeps // 4, k), idx

    def summarize(self, rec, burn, k):
        n_v, n_h = self.n_v, self.n_h
        out = {}
        for pre, M, n in (("", rec.mv / n_v, n_v), ("h", rec.mh / n_h, n_h)):
            Mf = M[burn:].reshape(-1, k)
            mabs, mmean, m2, m4, binder, chiabs = connected_moments(Mf, n)
            chi = n * Mf.var(0)
            for i in range(k):
                out[f"chi{pre}_u{i + 1}"] = float(chi[i]); out[f"chiabs{pre}_u{i + 1}"] = float(chiabs[i]); out[f"mabs{pre}_u{i + 1}"] = float(mabs[i]); out[f"m2{pre}_u{i + 1}"] = float(m2[i])
        ent = Q.entropy_summary(rec, burn, n_v + n_h)
        out.update({f"sig_{kk}": vv for kk, vv in ent.items()})
        out["flips"] = ent["flip_h"] * n_h + ent["flip_v"] * n_v if "flip_h" in ent else float(rec.flip_h[burn:].mean() * n_h + rec.flip_v[burn:].mean() * n_v)
        out["sig_flip_h"] = float(rec.flip_h[burn:].mean()); out["sig_flip_v"] = float(rec.flip_v[burn:].mean())
        return out

    def physical_reading(self, U, V, k, n_chains, n_sweeps, idx, comparator=None):
        """The same estimator through the PHYSICAL half steps: n_chains persistent chains started at the data rows idx, n_sweeps sweeps (one hidden and one
        visible transient of n_chains cycles each), the heat terms from the physical fields and decisions; returns the summary plus the energies."""
        n_v, n_h = self.n_v, self.n_h
        v = self.spins[idx].copy(); ch = comparison_chain(self.W(), self.m.a.numpy(), self.m.b.numpy(), self.S)
        o = self.phys.half_step(v, True, comparator); h = o["dec"]
        mv, mh, sh, sv, lh, lv, dEh, dEv, fh, fv = [], [], [], [], [], [], [], [], [], []
        E = dict(E_clamped=0.0, E_vdd=0.0, E_vddc=0.0, seconds=0.0, settle=0.0, undecided=0)
        for t in range(n_sweeps):
            o = self.phys.half_step(v, True, comparator); h_new = o["dec"]
            th = heat_terms(ch, o["z"], h, h_new, "h", self.phys.sigma_t_h, None, True)
            o2 = self.phys.half_step(h_new, False, comparator); v_new = o2["dec"]
            tv = heat_terms(ch, o2["z"], v, v_new, "v", self.phys.sigma_t_v, None, False)
            sh.append(th["sig"]); lh.append(th["lin"]); dEh.append(th["dE"]); fh.append(th["flip"])
            sv.append(tv["sig"]); lv.append(tv["lin"]); dEv.append(tv["dE"]); fv.append(tv["flip"])
            h, v = h_new, v_new
            mv.append(v @ U[:, :k]); mh.append(h @ V[:, :k])
            for kk in ("E_clamped", "E_vdd", "E_vddc"):
                E[kk] += float(o[kk].mean() + o2[kk].mean())
            E["seconds"] += o["seconds"] + o2["seconds"]; E["settle"] = max(E["settle"], o["settle_err"], o2["settle_err"])
        st = lambda xs: np.stack(xs)
        rec = Q.ChainRecord(mv=st(mv), mh=st(mh), sig_h=st(sh), sig_v=st(sv), lin_h=st(lh), lin_v=st(lv), dE_h=st(dEh), dE_v=st(dEv), flip_h=st(fh), flip_v=st(fv), v=torch.as_tensor(v), h=torch.as_tensor(h))
        out = self.summarize(rec, n_sweeps // 4, k)
        for kk in E:
            out[f"phys_{kk}"] = E[kk] / n_sweeps if kk not in ("settle", "undecided") else E[kk]
        out["phys_E_per_sweep_J"] = (E["E_clamped"] + E["E_vdd"] + E["E_vddc"]) / n_sweeps
        return out

    def dressed_reading(self, U, V, k, n_chains, n_sweeps, idx):
        """The dressed arm's estimator (DressedRun.chi_and_tau): the sampler's block Gibbs from the data rows idx; projections and flips."""
        gen = torch.Generator().manual_seed(777 + self.seed)
        x = torch.as_tensor(self.spins[idx], dtype=torch.float64); y = None
        mv, mh, fl = [], [], []
        for t in range(n_sweeps):
            x_new, y_new = self.sampler.gibbs(x, y, 1, gen)
            if y is not None:
                fl.append(float((y_new != y).double().mean() * self.n_h + (x_new != x).double().mean() * self.n_v))
            x, y = x_new, y_new
            mv.append((x @ torch.as_tensor(U[:, :k])).numpy()); mh.append((y @ torch.as_tensor(V[:, :k])).numpy())
        burn = n_sweeps // 4; out = {}
        for pre, M, n in (("", np.stack(mv) / self.n_v, self.n_v), ("h", np.stack(mh) / self.n_h, self.n_h)):
            Mf = M[burn:].reshape(-1, k); mabs, mmean, m2, m4, binder, chiabs = connected_moments(Mf, n); chi = n * Mf.var(0)
            for i in range(k):
                out[f"chi{pre}_u{i + 1}"] = float(chi[i]); out[f"chiabs{pre}_u{i + 1}"] = float(chiabs[i]); out[f"mabs{pre}_u{i + 1}"] = float(mabs[i]); out[f"m2{pre}_u{i + 1}"] = float(m2[i])
        out["flips"] = float(np.mean(fl[burn:])) if len(fl) > burn else float("nan")
        return out

    def weff(self, U, k):
        W = torch.as_tensor(self.W()); out = []
        if self.arm == "dressed":
            ch = Q.ProbitChain(W, g_h=self.prb.g_h, g_v=self.prb.g_v)
            return [Q.effective_coupling_probit(ch, U[:, i]) for i in range(k)]
        ch = comparison_chain(self.W(), self.m.a.numpy(), self.m.b.numpy(), self.S)
        return [Q.effective_coupling_circuit(ch, U[:, i]) for i in range(k)]

    # ----- checkpoint -------------------------------------------------------------------------------------------------
    def checkpoint(self, step):
        S = self.S; W = self.W(); U, Sv, Vt = rkm.svd_np(W); V = Vt.T; k = 2
        al = rkm.alignment(U, self.modes, 3)
        row = dict(step=step, t=time.time() - self.t0, sv1=float(Sv[0]), sv2=float(Sv[1]), sv_median=float(np.median(Sv)), w_rms=float(W.std()), w_absmax=float(np.abs(W).max()),
                   align_u1=float(al[0].max()), best_mode_u1=int(np.argmax(al[0])), align_u2=float(al[1].max()), mode0_align=float(al[:, 0].max()),
                   cos_dW_init=float("nan"))
        we = self.weff(U, k); row["weff_u1"], row["weff_u2"] = we[0], we[1]
        if self.arm in ("phys_ideal", "phys_latch") and hasattr(self, "_acc") and self._acc["n"]:
            a = self._acc; n = a["n"]
            row.update(train_sig=a["sig"] / n, train_lin=a["lin"] / n, train_flips=a["flips"] / n, train_E_clamped_J=a["E_clamped"] / n, train_E_vdd_J=a["E_vdd"] / n, train_E_vddc_J=a["E_vddc"] / n,
                       train_settle_err_V=a["settle"], train_seconds=a["seconds"], ng_transients=self.phys.stats["n_transients"], ng_seconds=self.phys.stats["seconds"], ng_undecided=self.phys.stats["undecided"])
            self._acc = None
        chi_due = step % S["chi_every"] == 0 or step == self.steps
        if chi_due:
            if self.arm == "dressed":
                idx = self.rng.choice(self.spins.shape[0], S["chi_chains"], replace=True)
                row.update(self.dressed_reading(U, V, k, S["chi_chains"], S["chi_sweeps"], idx))
            else:
                rd, idx = self.chain_reading(W, U, V, k, S["chi_chains"], S["chi_sweeps"])
                row.update(rd)
                phys_due = self.arm == "phys_ideal" and (step % S["phys_chi_every"] == 0 or step == self.steps)
                latch_due = self.arm == "phys_latch" and (step % S["latch_chi_every"] == 0 or step == self.steps)
                if phys_due or latch_due:
                    t1 = time.time()
                    nc, ns = (S["chi_chains"], S["chi_sweeps"]) if phys_due else (S["latch_chi_chains"], S["latch_chi_sweeps"])
                    idx2 = idx[:nc]
                    pr = self.physical_reading(U, V, k, nc, ns, idx2)
                    if latch_due:                     # the chain's and the ideal comparator's readings at the SAME chains and sweeps for the paired comparison
                        cr, _ = self.chain_reading(W, U, V, k, nc, ns, seed_offset=0)
                        pr.update({f"chain_small_{kk}": vv for kk, vv in cr.items()})
                    pr.update(step=step, n_chains=nc, n_sweeps=ns, seconds=time.time() - t1)
                    self.phys_chi.append(pr)
                    row.update({f"phys_{kk}": vv for kk, vv in pr.items() if kk.startswith(("chi", "mabs", "m2", "sig_", "flips", "phys_"))})
                    jdump(self.phys_chi, self.dir / "phys_chi.json")
        self.metrics.append(row); self.W_steps.append(W.copy()); self.W_step_ids.append(step)
        return row

    def save(self):
        keys = sorted({k for r in self.metrics for k in r}, key=lambda s: (s != "step", s))
        with open(self.dir / "metrics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
            for r in self.metrics:
                w.writerow({k: r.get(k, "") for k in keys})
        np.savez(self.dir / "W_steps.npz", steps=np.array(self.W_step_ids), W=np.array(self.W_steps), W_init=self.W_init, W_final=self.W(),
                 x_free=self.x_free, modes=self.modes)
        if self.arm in ("phys_ideal", "phys_latch"):
            jdump(dict(self.phys.stats), self.dir / "ngspice_stats.json")

    def train(self):
        lp = self.dir / "log.txt"
        log(lp, f"start {self.id} rate {self.rate:.4g} steps {self.steps} comparator {self.phys.comparator} sigma_t h {self.phys.sigma_t_h:.4f} v {self.phys.sigma_t_v:.4f}")
        r = self.checkpoint(0); log(lp, f"step 0 weff {r['weff_u1']:.3f} chi1 {r.get('chi_u1', float('nan')):.4f} chih1 {r.get('chih_u1', float('nan')):.4f}")
        for step in range(1, self.steps + 1):
            self.update()
            if step % self.S["every"] == 0 or step == self.steps:
                r = self.checkpoint(step)
                if step % 100 == 0 or step == self.steps:
                    log(lp, f"step {step} sv1 {r['sv1']:.4g} weff {r['weff_u1']:.3f} {r['weff_u2']:.3f} al {r['align_u1']:.2f} chi1 {r.get('chi_u1', float('nan')):.4f} chih1 {r.get('chih_u1', float('nan')):.4f} "
                            f"lin {r.get('sig_sigma_lin_cv', float('nan')):.3f} flips {r.get('flips', float('nan')):.2f} pchi1 {r.get('phys_chi_u1', float('nan')):.4f} tr_flips {r.get('train_flips', float('nan')):.2f} "
                            f"ng {self.phys.stats['seconds']:.0f}s {time.time() - self.t0:.0f}s")
                    self.save()
        self.save(); log(lp, f"done {self.id} {time.time() - self.t0:.0f}s ngspice {self.phys.stats['seconds']:.0f}s transients {self.phys.stats['n_transients']} undecided {self.phys.stats['undecided']}")


# ---------------------------------------------------------------------------------------------------------------------
# Part 1: the calibration of the comparator and the fields
# ---------------------------------------------------------------------------------------------------------------------
def probit_reader(z_rows, zgrid, dec, z, t, dv, sigma_t, undecided=0):
    """Part 1 (ii)'s reader on a calibration bank (the inline reader of `cmd_calib`, factored unchanged at the landing so it can be tested on a synthetic
    bank): z_rows (cycles, nodes) the INTENDED levels on the grid zgrid, dec the decisions in +-1, z the measured free-node voltages (centered), t the
    threshold samples, dv the latch inputs' difference, sigma_t the probit's width. Returns the per-level bins (binned by the intended level: the measured z
    differs from it by the latch's loading, up to 1e-5 V) with P(+ | z) against Phi(z / sigma_t), the threshold samples' rms and mean, the probit-regressed
    sigma (the maximum likelihood on the measured z), the bins' z-scores and the latch's agreement with the sign of its own inputs."""
    from scipy.special import ndtr
    from scipy.optimize import minimize_scalar
    bins = {}
    for zz in zgrid:
        sel = np.abs(z_rows - zz) < 1e-9
        if sel.sum():
            bins[float(zz)] = dict(n=int(sel.sum()), p_plus=float((dec[sel] > 0).mean()), p_probit=float(ndtr(zz / sigma_t)), z_measured_mean=float(z[sel].mean()), z_measured_max_dev=float(np.abs(z[sel] - zz).max()))
    zv = z.ravel(); dz = dec.ravel()
    nll = lambda s: -np.sum(np.log(np.clip(np.where(dz > 0, ndtr(zv / s), ndtr(-zv / s)), 1e-300, None)))
    fit = minimize_scalar(nll, bounds=(0.3 * sigma_t, 3 * sigma_t), method="bounded")
    dev = np.array([(b["p_plus"] - b["p_probit"]) / math.sqrt(max(b["p_probit"] * (1 - b["p_probit"]), 1e-9) / b["n"]) for b in bins.values()])
    ideal = np.where(dv >= 0, 1.0, -1.0)
    return dict(sigma_t_V=sigma_t, t_rms_V=float(t.std()), t_mean_V=float(t.mean()), sigma_fit_V=float(fit.x), sigma_fit_over_sigma_t=float(fit.x / sigma_t),
                bins=bins, z_bins_max=float(np.abs(dev).max()), z_bins_rms=float(np.sqrt((dev ** 2).mean())), latch_vs_ideal_agree=float((dec == ideal).mean()),
                latch_vs_ideal_disagree_dv_max_V=float(np.abs(dv[dec != ideal]).max()) if (dec != ideal).any() else 0.0, undecided=undecided,
                disagree_dv_quantiles_V=np.quantile(np.abs(dv[dec != ideal]), [0.5, 0.9, 0.99, 1.0]).tolist() if (dec != ideal).any() else [], n_disagree=int((dec != ideal).sum()))


def cmd_calib(a):
    """(i) the DC fields against the chain's on random clamped patterns (an .op per pattern and the transient's strobe reading), (ii) the latch's decisions
    with the TRRANDOM reference against the probit at sigma_t over n_dec decisions per node for each layer of each shape, (iii) the energies per half step."""
    from clln_edges.spice.runner import NgspiceRunner
    S = dict(SETTING); out = dict(when=utcnow(), setting=S, shapes={})
    lp = ROOT / "calib" / "log.txt"; (ROOT / "calib").mkdir(parents=True, exist_ok=True)
    for shape in a.shapes:
        n_v, n_h = SHAPES[shape]; ph = PhysicalRKM(n_v, n_h, 0, S, comparator="latch"); W = ph.W()
        rec = {}
        # (i) the fields: a DC .op of the bare network (no comparator) on 50 random patterns against the chain's field; and the transient's strobe reading with the latch
        rng = np.random.default_rng(5)
        for free_is_hidden, name in ((True, "hidden"), (False, "visible")):
            Wm = W if free_is_hidden else W.T; n_c, n_f = Wm.shape
            rows = rng.choice([-1.0, 1.0], (50, n_c))
            net, save = half_step_netlist(Wm, np.zeros(n_f), (rows > 0).astype(float), 0.3, 1, S, latch=False)
            netop = net.replace(f".tran {S['tstep']:g}", "* no tran").replace(".end", ".op\n.end")
            # the .op path: the PWL sources at t = 0 give the first row; use set_sources for the others
            run = NgspiceRunner(net.split(".save")[0] + ".save " + " ".join(f"v(fp{j})" for j in range(n_f)) + "\n.op\n.end")
            errs_op = []
            for c in range(rows.shape[0]):
                run.set_sources({f"VCP{i}": float(rows[c, i] > 0) * S["v0"] for i in range(n_c)} | {f"VCN{i}": float(rows[c, i] < 0) * S["v0"] for i in range(n_c)})
                vals = run.op(); fp = np.array([vals[f"fp{j}"] for j in range(n_f)])
                errs_op.append(float(np.abs(fp - S["v0"] / 2 - ph.field(rows[c:c + 1], free_is_hidden)[0]).max()))
            o_ideal = ph.half_step(rows, free_is_hidden, "ideal"); o_latch = ph.half_step(rows, free_is_hidden, "latch")
            rec[name] = dict(n_free=n_f, field_err_op_max_V=max(errs_op), field_err_op_median_V=float(np.median(errs_op)), field_err_tran_ideal_V=o_ideal["settle_err"], field_err_tran_latch_V=o_latch["settle_err"],
                             E_clamped_per_cycle_J=float(o_latch["E_clamped"].mean()), E_vdd_per_cycle_J=float(o_latch["E_vdd"].mean()), E_vddc_per_cycle_J=float(o_latch["E_vddc"].mean()),
                             E_vddc_per_decision_J=float(o_latch["E_vddc"].mean() / n_f), E_vdd_ideal_per_cycle_J=float(o_ideal["E_vdd"].mean()), seconds_latch=o_latch["seconds"], seconds_ideal=o_ideal["seconds"],
                             latch_vs_ideal_agree=float((o_latch["dec"] == np.where(o_latch["dv"] >= 0, 1.0, -1.0)).mean()), z_rms_V=float(o_latch["z"].std()))
            log(lp, f"{shape} {name}: field err op {max(errs_op):.2e} tran ideal {o_ideal['settle_err']:.2e} latch {o_latch['settle_err']:.2e} V; E clamped {rec[name]['E_clamped_per_cycle_J']:.3e} vdd {rec[name]['E_vdd_per_cycle_J']:.3e} vddc/decision {rec[name]['E_vddc_per_decision_J']:.3e} J")
        # (ii) the comparator against the probit: the free node driven through a declared z grid by replacing the network with a source per node
        for free_is_hidden, name in ((True, "hidden"), (False, "visible")):
            n_f = n_h if free_is_hidden else n_v; sigma_t = ph.sigma_t_h if free_is_hidden else ph.sigma_t_v
            n_cyc = a.n_dec; rng2 = np.random.default_rng(11 + int(free_is_hidden))
            zgrid = np.linspace(-2.5, 2.5, 21) * sigma_t
            z_rows = rng2.choice(zgrid, (n_cyc, n_f))
            decs = []; zs = []; ts = []; dvs = []; E = 0.0; secs = 0.0; und = 0
            for j0 in range(0, n_f, S["bank_max"]):
                js = list(range(j0, min(n_f, j0 + S["bank_max"]))); nb = len(js)
                for c0 in range(0, n_cyc, 128):
                    cyc = list(range(c0, min(n_cyc, c0 + 128)))
                    # a "network" of one clamped node per free node: W = diag(1 / (1 - r_att))... simpler: drive fp through a 1 mS edge from a source at v0/2 + z/(1 - g/M) ...
                    # exact: a single edge of conductance G from the clamped + node at voltage V_c: fp = (G V_c + g_leak v0) / (G + g_leak) -> V_c = ((G + g) (v0/2 + z) - g v0) / G
                    G = 1e-3; g = S["g_leak"]; v0 = S["v0"]
                    Vc = ((G + g) * (v0 / 2 + z_rows[np.ix_(cyc, js)]) - g * v0) / G
                    rows01 = Vc / v0                      # the PWL takes rows01 v0 as the + node level (any real value); the - node level is irrelevant here
                    Wd = np.eye(nb) * G
                    ph.rnd += 1
                    net, save = half_step_netlist(Wd, np.zeros(nb), rows01, sigma_t, ph.rnd, S, latch=True)
                    t0 = time.perf_counter(); r = run_tran_vectors(net, save); secs += time.perf_counter() - t0
                    rd = read_half_step(r, save, nb, nb, len(cyc), rows01, True, S)
                    decs.append(rd["dec"]); zs.append(rd["z"]); ts.append(rd["t"]); dvs.append(rd["dv"]); E += rd["E_vddc"].sum(); und += rd["undecided"]
            dec = np.concatenate(decs, 0) if n_f <= S["bank_max"] else np.concatenate([np.concatenate(decs[i::((n_f + S['bank_max'] - 1) // S['bank_max'])], 0) for i in range(0)], 1) if False else None
            # assemble per bank (banks are sequential in js, cycles within): rebuild (n_cyc, n_f)
            nbk = (n_f + S["bank_max"] - 1) // S["bank_max"]; ncb = (n_cyc + 127) // 128
            dec = np.zeros((n_cyc, n_f)); z = np.zeros((n_cyc, n_f)); t = np.zeros((n_cyc, n_f)); dv = np.zeros((n_cyc, n_f))
            q = 0
            for bi in range(nbk):
                js = list(range(bi * S["bank_max"], min(n_f, (bi + 1) * S["bank_max"])))
                for ci in range(ncb):
                    cyc = list(range(ci * 128, min(n_cyc, (ci + 1) * 128)))
                    dec[np.ix_(cyc, js)] = decs[q]; z[np.ix_(cyc, js)] = zs[q]; t[np.ix_(cyc, js)] = ts[q]; dv[np.ix_(cyc, js)] = dvs[q]; q += 1
            # the probit test: P(+ | z) against Phi(z / sigma_t) per z bin; the threshold samples' rms; the fitted sigma (probit regression on the decisions)
            rec[f"probit_{name}"] = dict(n_free=n_f, n_dec_per_node=n_cyc, **probit_reader(z_rows, zgrid, dec, z, t, dv, sigma_t, undecided=und),
                                         E_vddc_per_decision_J=float(E / dec.size), seconds=secs)
            log(lp, f"{shape} probit {name}: {n_f} nodes x {n_cyc}: sigma_fit / sigma_t {fit.x / sigma_t:.4f}, t rms {t.std():.4f} (sigma_t {sigma_t:.4f}), max |z| over bins {np.abs(dev).max():.2f}, latch == ideal {rec[f'probit_{name}']['latch_vs_ideal_agree']:.5f}, undecided {und}, {secs:.0f}s")
        out["shapes"][shape] = rec
        jdump(out, ROOT / "calib" / a.out)
    print("wrote", ROOT / "calib" / a.out)


def cmd_trrandom(a):
    """Part 1 (ii) a: the TRRANDOM generator itself against the Gaussian: n_src sources x n_cyc cycles sampled mid-cycle, the moments, the tail
    fractions, the Kolmogorov-Smirnov test, the lag-1 autocorrelation within a source and the correlation across sources in one cycle."""
    from scipy import stats
    n, ncyc, T, sig = a.n_src, a.n_cyc, 1.0 / SETTING["f_clk"], 0.3
    L = [".title trrandom", f".options rndseed={a.seed}"] + [f"VT{j} thr{j} 0 dc 0 TRRANDOM(2 {T:.6g} 0 {sig})\nR{j} thr{j} 0 1k" for j in range(n)]
    L += [".save " + " ".join(f"v(thr{j})" for j in range(n)), f".tran 20p {ncyc * T:.6g}", ".end"]
    r = run_tran_vectors("\n".join(L), [f"v(thr{j})" for j in range(n)]); tm = r["time"]
    ks = np.searchsorted(tm, (np.arange(ncyc) + 0.5) * T)
    Xs = np.stack([r[f"v(thr{j})"][ks] for j in range(n)], 1) / sig; X = Xs.ravel()
    hold = max(float(np.abs(r[f"v(thr{j})"][np.searchsorted(tm, (np.arange(ncyc) + f) * T)] - r[f"v(thr{j})"][ks]).max()) for j in range(min(n, 4)) for f in (0.1, 0.9))
    out = dict(n_samples=int(X.size), mean=float(X.mean()), std=float(X.std()), std_se=float(1 / math.sqrt(2 * X.size)), skew=float(stats.skew(X)), kurtosis_excess=float(stats.kurtosis(X)),
               p_abs_gt_1=float(np.mean(np.abs(X) > 1)), p_abs_gt_2=float(np.mean(np.abs(X) > 2)), p_abs_gt_3=float(np.mean(np.abs(X) > 3)), gauss=dict(p1=0.3173, p2=0.0455, p3=0.0027),
               ks_p=float(stats.kstest(X, "norm").pvalue), lag1_autocorr_within=float(np.mean([np.corrcoef(Xs[:-1, j], Xs[1:, j])[0, 1] for j in range(n)])),
               corr_across_sources=float(np.mean([np.corrcoef(Xs[:, i], Xs[:, (i + 1) % n])[0, 1] for i in range(n)])), held_within_cycle_max_dev=hold, seed=a.seed, n_src=n, n_cyc=ncyc)
    jdump(out, ROOT / "calib" / "trrandom.json"); print(json.dumps(out))


# ---------------------------------------------------------------------------------------------------------------------
# Part 3: what enters and what does not (the transients)
# ---------------------------------------------------------------------------------------------------------------------
def cmd_part3(a):
    """(a) the relaxation of the free nodes after a step of the clamped pattern against the latch's decision time, (b) the kickback on the tap and the node
    with the symmetric and the asymmetric reference, (c) the latch's input-referred offset: nominal by bisection and under Pelgrom mismatch of the input
    pair (delvto draws), node-referred through the attenuator, against sigma_t."""
    S = dict(SETTING); S["tstep"] = 1e-12; S["opts"] = S["opts_fine"]
    out = dict(when=utcnow(), shape="24x8"); n_v, n_h = 24, 8
    ph = PhysicalRKM(n_v, n_h, 0, S, comparator="latch"); W = ph.W()
    rng = np.random.default_rng(3); rows = rng.choice([-1.0, 1.0], (3, n_v))
    T = 1.0 / S["f_clk"]
    # (a) and (b): one hidden transient of 3 cycles at 1 ps, the node and tap traces saved
    for sym, name in ((True, "sym"), (False, "asym")):
        net, save = half_step_netlist(W, np.zeros(n_h), (rows > 0).astype(float), ph.sigma_t_h, 7, S, latch=True, sym_ref=sym, save_extra=["v(clk)", "v(outp0)", "v(outn0)", "v(tail0)"])
        r = run_tran_vectors(net, save); tm = r["time"]
        rd = read_half_step(r, save, n_v, n_h, 3, (rows > 0).astype(float), True, S)
        zc = ph.field(rows, True)
        # settle: time after the cycle start (the PWL ramp of 30 ps ends at T - 30 ps of the previous cycle... the sources step at c T over 30 ps) until |fp - fp_dc| < 1 percent of the step
        settle = []
        for c in (1, 2):
            fp = r["v(fp0)"]; target = S["v0"] / 2 + zc[c, 0]; prev = S["v0"] / 2 + zc[c - 1, 0]
            m = (tm >= c * T) & (tm < (c + 0.5) * T)
            ok = np.abs(fp[m] - target) < 0.01 * max(abs(target - prev), 1e-6)
            k = np.argmax(ok) if ok.any() else None
            settle.append(float(tm[m][k] - c * T) if k is not None else None)
        # the decision time: |yp - yn| > vdd/2 after the edge at (c + 0.5) T
        tdec = []
        for c in range(3):
            m = (tm >= (c + 0.5) * T) & (tm < (c + 1) * T); dy = np.abs(r["v(yp0)"][m] - r["v(yn0)"][m]); k = np.argmax(dy > 0.5 * S["v0"])
            tdec.append(float(tm[m][k] - (c + 0.5) * T) if (dy > 0.5 * S["v0"]).any() else None)
        # kickback: the excursion of tp0 and fp0 during the evaluation (from the edge) relative to their strobe values
        kb = []
        for c in range(3):
            # the evaluation window up to 40 ps before the cycle's end (the next pattern's 30 ps source ramp starts at T - 30 ps)
            ks = int(np.searchsorted(tm, (c + S["strobe"]) * T)); m = (tm >= (c + 0.5) * T) & (tm < (c + 1) * T - 40e-12)
            def exc(name):
                return np.abs(r[name][m] - r[name][ks])
            def recovered(name, tol):
                d = exc(name); over = np.where(d > tol)[0]
                return float(tm[m][over[-1]] - (c + 0.5) * T) if over.size else 0.0          # the last time the excursion exceeds tol after the edge
            kb.append(dict(tap_excursion_V=float(exc("v(tp0)").max()), node_excursion_V=float(exc("v(fp0)").max()), ref_excursion_V=float(exc("v(ref0)").max()),
                           tap_minus_ref_excursion_V=float(np.abs((r["v(tp0)"][m] - r["v(ref0)"][m]) - (r["v(tp0)"][ks] - r["v(ref0)"][ks])).max()),
                           tap_recovered_1mV_s=recovered("v(tp0)", 1e-3), node_recovered_1mV_s=recovered("v(fp0)", 1e-3), diff_recovered_1mV_s=None))
            d = np.abs((r["v(tp0)"][m] - r["v(ref0)"][m]) - (r["v(tp0)"][ks] - r["v(ref0)"][ks])); over = np.where(d > 1e-3)[0]
            kb[-1]["diff_recovered_1mV_s"] = float(tm[m][over[-1]] - (c + 0.5) * T) if over.size else 0.0
        out[name] = dict(settle_1pct_s=settle, t_decision_s=tdec, kickback=kb, rc_node_s=S["c_node"] / float((np.abs(W).sum(0) + S["g_leak"]).mean()), dec=rd["dec"].tolist(), dv_mV=(rd["dv"] * 1e3).tolist())
        np.savez(ROOT / "part3" / f"traces_{name}.npz", time=tm, **{k: r[k] for k in ("v(fp0)", "v(tp0)", "v(ref0)", "v(clk)", "v(outp0)", "v(outn0)", "v(yp0)", "v(yn0)", "v(tail0)", "i(vddc)")})
    # (c) the offset: one latch through the dividers, the node driven by a source, dv scanned by bisection for the nominal and for mismatch draws
    def decide(dvs, mismatch=None, n_rep=1):
        """The latch's decisions at the node-referred differentials dvs (V) with the threshold noise OFF (sigma 0): the + node at v0/2 + dv through a 1 mS edge."""
        G = 1e-3; g = S["g_leak"]; v0 = S["v0"]
        Vc = ((G + g) * (v0 / 2 + np.asarray(dvs)) - g * v0) / G
        rows01 = (Vc / v0)[:, None]
        net, save = half_step_netlist(np.eye(1) * G, np.zeros(1), rows01, 1e-12, 1, S, latch=True, mismatch=mismatch)
        r = run_tran_vectors(net, save); rd = read_half_step(r, save, 1, 1, rows01.shape[0], rows01, True, S)
        return rd["dec"][:, 0]
    def offset(mismatch=None):
        lo, hi = -0.2, 0.2
        d = decide([lo, hi], mismatch)
        if d[0] == d[1]:
            return float("nan")
        for _ in range(16):
            mid = 0.5 * (lo + hi); dm = decide([mid], mismatch)[0]
            if dm == d[0]:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)
    out["offset_nominal_node_referred_V"] = offset()
    sig_vt = 3.5e-3 / math.sqrt(S["wn"] * 1e6 * S["l"] * 1e6)       # Pelgrom A_VT 3.5 mV um at W 1 um, L 65 nm (the pixel tasks' model)
    draws = np.random.default_rng(17).standard_normal((a.n_draws, 2)) * sig_vt
    offs = [offset(mismatch=draws[i:i + 1]) for i in range(a.n_draws)]
    out["pelgrom"] = dict(A_VT_mV_um=3.5, sigma_vt_per_device_V=sig_vt, n_draws=a.n_draws, draws_V=draws.tolist(), offset_node_referred_V=offs,
                          offset_rms_node_referred_V=float(np.nanstd(offs)), offset_rms_latch_referred_V=float(np.nanstd(offs)) * S["r_att"], offset_mean_node_referred_V=float(np.nanmean(offs)),
                          offset_absmax_node_referred_V=float(np.nanmax(np.abs(offs))), n_nan=int(np.sum(~np.isfinite(offs))),
                          sigma_t_h_V=ph.sigma_t_h, sigma_t_v_V=ph.sigma_t_v, offset_over_sigma_t_h=float(np.nanstd(offs)) / ph.sigma_t_h, offset_over_sigma_t_v=float(np.nanstd(offs)) / ph.sigma_t_v)
    jdump(out, ROOT / "part3" / "part3.json"); print(json.dumps({k: v for k, v in out.items() if k != "pelgrom"}, indent=1)[:3000]); print("pelgrom rms node-referred", out["pelgrom"]["offset_rms_node_referred_V"])


# ---------------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------------
def claim(rid):
    d = ROOT / "claims"; d.mkdir(parents=True, exist_ok=True)
    try:
        (d / rid).mkdir(); return True
    except FileExistsError:
        return False


def cmd_run(a):
    torch.set_num_threads(1)
    S = dict(SETTING)
    if a.chi_every:
        S["chi_every"] = a.chi_every
    if a.phys_chi_every:
        S["phys_chi_every"] = a.phys_chi_every
    if a.chi_chains:
        S["chi_chains"] = a.chi_chains; S["latch_chi_chains"] = min(S["latch_chi_chains"], a.chi_chains)
    if a.chi_sweeps:
        S["chi_sweeps"] = a.chi_sweeps; S["latch_chi_sweeps"] = min(S["latch_chi_sweeps"], a.chi_sweeps)
    rid = run_id(a.arm, a.shape, a.seed, a.tag)
    d = ROOT / "runs" / rid
    if (d / "log.txt").exists() and "done" in open(d / "log.txt").read() and not a.fresh:
        print("exists", rid); return
    if not a.noclaim and not claim(rid):
        print("claimed", rid); return
    r = Row(a.arm, a.shape, a.seed, S, steps=a.steps, tag=a.tag, rate_mult=a.rate_mult)
    r.train()


def cmd_lane(a):
    """Pull rows from the rows file (one `arm shape seed [steps]` per line) in order, claiming each; stop at the end."""
    torch.set_num_threads(1)
    for line in open(a.rows):
        parts = line.split()
        if not parts or parts[0].startswith("#"):
            continue
        arm, shape, seed = parts[0], parts[1], int(parts[2]); steps = int(parts[3]) if len(parts) > 3 and "=" not in parts[3] else None
        S = dict(SETTING); tag = ""
        for kv in [q for q in parts[3:] if "=" in q]:            # setting overrides, e.g. c_node=5e-15 (the tag names them: c_node5e-15)
            k, v = kv.split("="); S[k] = type(SETTING[k])(float(v)) if isinstance(SETTING[k], (int, float)) else v; tag += f"{k}{v}"
        rid = run_id(arm, shape, seed, tag)
        d = ROOT / "runs" / rid
        if (d / "log.txt").exists() and "done" in open(d / "log.txt").read():
            continue
        if not claim(rid):
            continue
        print(utcnow(), "lane starts", rid, flush=True)
        Row(arm, shape, seed, S, steps=steps, tag=tag).train()


def cmd_bench(a):
    """The cost of the half steps per arm and shape (one update's transients) and of the estimators."""
    torch.set_num_threads(1); out = {}
    for shape in a.shapes:
        n_v, n_h = SHAPES[shape]; rec = {}
        for comp in ("ideal", "latch"):
            ph = PhysicalRKM(n_v, n_h, 0, SETTING, comparator=comp); rng = np.random.default_rng(0)
            o = ph.half_step(rng.choice([-1.0, 1.0], (128, n_v)), True); o2 = ph.half_step(rng.choice([-1.0, 1.0], (64, n_h)), False)
            rec[comp] = dict(hidden_128_s=o["seconds"], visible_64_s=o2["seconds"], update_s=o["seconds"] + o2["seconds"], settle_err_V=max(o["settle_err"], o2["settle_err"]),
                             est_update_h_per_1000=(o["seconds"] + o2["seconds"]) * 1000 / 3600, est_phys_chi_s=(o["seconds"] + o2["seconds"] * 2) * SETTING["chi_sweeps"])
            print(shape, comp, json.dumps(rec[comp]), flush=True)
        out[shape] = rec
    jdump(out, ROOT / "bench.json")


def cmd_declare(a):
    """The predictions and tolerances, before any row (the pilots under pilots/ are the sizing record, not rows)."""
    p = ROOT / "declared.json"
    if p.exists() and not a.force:
        print("exists; amend instead"); return
    dec = dict(
        declared_at=utcnow(), task="clln-e4-rkm-physical", base_commit=os.popen("git rev-parse --short HEAD").read().strip(),
        question="does the binarized Kirchhoff machine built as an ngspice circuit (twin resistor network, StrongARM comparators with a sampled Gaussian reference) reproduce the chain's fields, its probit conditionals, its first transition under the contrastive rule, its heat and flip laws; and what of the circuit enters the chain",
        design=dict(shapes=SHAPES, beta=SETTING["beta"], sigma_t_V={s: dict(h=0.5 / math.sqrt(SETTING["beta"] * SHAPES[s][0]), v=0.5 / math.sqrt(SETTING["beta"] * SHAPES[s][1])) for s in SHAPES},
                    biases="frozen at zero on every arm (the thread's bias-frozen control arm): with trainable biases at these sizes the visible biases reach the 8e-3 S clip within about 600 updates at the sized rate and absorb the mean mode, after which no susceptibility rises (pilots/chain_pilot2.log, nine rows); the thread's beta 0.1 cannot order at all at these shapes (the circuit's round-trip gain along a uniform mode is bounded by (2/pi) beta sqrt(N_v N_h) = 0.88 at (24, 8) and 1.02 at (16, 16); pilots/chain_pilot.log)",
                    rate="the collapse scout's sized rate 1.275e-5 (1x) at (24, 8) and (16, 16), 2x at (8, 24) (its visible layer of 8 nodes bounds the mode's gain near 1 and the crossover is slower; pilots/chain_pilot4.log), 3000 updates, PCD-1 with 64 persistent chains and minibatch 64, the paper's clip 8e-3 S",
                    comparator="Part O's StrongARM (PTM 65 nm, 1 V, w 1 / 2 um, 10 fF loads; its own supply through 1 ohm with 10 pF of decoupling, without which ngspice's step control aborts on the bank's step current) at 2.5 GHz behind symmetric resistive dividers (r = 1/4, total 1 / g_leak = 10 kohm) to vdd on the + nodes and to ground on the - nodes; the reference v0/2 + t through an identical divider; t from TRRANDOM held per cycle; the ideal arm the sign of the same taps at the strobe",
                    arms=dict(phys_ideal="the network transient with the ideal comparator on every half step of training and of the estimator (phys_chi_every 200, 128 chains x 300 sweeps)", phys_latch="the same with the latch bank on every half step of training; the physical estimator with the latch at 32 chains x 100 sweeps every 500 updates beside the chain reading on the same W; one row (24x8 seed 0)", chain="the thread's binarized chain (rkm.TwinRKM) from the same init, data stream and rate", dressed="the dressed one-temperature machine's walk on the matched RBM (experiments/e4_rkm_dressed_dynamics.DressedSampler, c mode A) from the same init, stream and rate")),
        part1=dict(
            fields="(i) the DC node voltages of the bare network (an .op per pattern) equal the chain's field with the rail leak, (s W / 2 + g_leak v0 / 2) / M, within 1e-9 V on every node of 50 random patterns per layer; the transient's strobe reading (0.48 T after the cycle start, 50 fF nodes, 30 ps source ramps) within 1e-7 V with the ideal comparator and within 1e-5 V with the latch attached (the latch's gate leakage and the previous cycle's kickback)",
            comparator="(ii) over 10000 decisions per node with the node driven through 21 levels of z in [-2.5, 2.5] sigma_t and the TRRANDOM reference: the empirical P(+ | z) per level within 3 standard errors of Phi(z / sigma_t) on at least 19 of 21 levels per layer, the probit-regressed sigma within 3 percent of sigma_t, the threshold samples' rms within 3 percent of sigma_t, the latch's decision equal to the sign of its own inputs on more than 99.9 percent of the decisions (the disagreements at |dv| under 50 uV), no undecided latch",
            energy="(iii) the energies per half step from the sources: the clamped layer's sources deliver about sum over pairs 2 |w| d^2 times the cycle (predicted 10 to 40 pJ per hidden half step at (24, 8): 192 pairs x 1e-3 S x about 0.1 V^2 x 2 x 0.4 ns), the comparator supply 40 to 90 fJ per decision (Part O's 42 to 67 fJ plus the output inverters' and the dividers' share), and the Joule per sweep reported beside the chain's nats per sweep"),
        part2=dict(
            crossover="at these sizes the chain's first transition is a rounded crossover, not a peak: w_eff along u1 crosses 1 within 600 to 900 updates at (24, 8) and (16, 16) (at (8, 24) it plateaus at 0.95 to 0.99), the visible chi along u1 rises from 0.08 to a plateau of 0.15 to 0.16 by 1500 updates (2.0x), the hidden one from 0.15 to 0.38 to 0.47 (2.5 to 3x), the connected visible chi has a weak peak (0.037 to 0.039 at 650 to 1450 against 0.025 at the init), the flips per sweep fall from 13.5 to 11.7 to 11.9 (pilots/chain_pilot4.log, three seeds); the physical rows are read against the chain's three-seed ranges at matched steps",
            predictions={
                "P2.1 chi within the chain's spread": "the physical ideal rows' visible and hidden chi along u1 at the plateau (the mean over the checkpoints from 1500 to 3000) lie within the chain's three-seed range at the same steps extended by 10 percent, on all three shapes; the latch row's physical estimator (32 chains x 100 sweeps) within 25 percent of the chain reading on the same W at every checkpoint",
                "P2.2 the own-size split": "chi_h / chi_v along (u1, v1) at the plateau against the brief's sqrt(N_h / N_v): declared band within 20 percent; the chain's own value at these sizes reads 2.4 to 2.9 at (24, 8) against sqrt(1/3) = 0.58, so the brief's clause is expected to FAIL on the chain and the physical machine alike (the 1/N normalization of the thread's chi makes the smaller layer's chi the larger: chi = var(u . s) / N); the physical row is held to the chain's ratio within 20 percent instead",
                "P2.3 the heat law": "sigma_lin / sigma_lin(0) against e = m_v1 m_h1 (m in the sqrt N normalization, the Part V variable): k_e in 1.6 to 2.4 on the chain and on the physical rows; the chain's pilot reads a fall of 0.58 to 0.54 with e up to 0.20 and a seed whose heat rises (pilots/chain_pilot4.log), so the band is declared as the brief asks and expected to be met on at most one shape",
                "P2.4 the flips law": "flips / flips(0) = 1 - k_f f with f = (N_v m_v^2 + N_h m_h^2) / (N_v + N_h): k_f in 0.9 to 1.1 on the physical rows (the chain's pilot: flips 13.5 to 11.8 at f 0.17: k_f 0.74 to 0.87, so the band is expected to be missed by 0.1 to 0.2 at these sizes)",
                "P2.5 the kink": "the two-segment fit of sigma_lin against w_eff breaks before the connected visible chi's peak step on the physical rows (declared as the brief asks; at these sizes the chain's heat series is noisy at the 10 percent level over 128 x 300 sweeps and the clause may be unreadable)",
                "P2.6 the walk": "cos(W_phys(t) - W_0, W_chain(t) - W_0) above 0.99 at matched updates from 500 updates on, on every shape and seed, and cos against the dressed machine's walk above 0.95 (the dressed arm reproduced the two-temperature walk at 0.99996 at N 500 to 2000, Part Y; at N 14 to 16 the per-update noise of 64 chains is a larger share of the walk)",
                "P2.7 the latch row": "the latch row's walk against the ideal row's from the same seed: cos above 0.99 from 500 updates on; its decisions equal to the sign of its inputs on more than 99.9 percent of the training decisions; no undecided latch"},
            seeds="three seeds per shape on phys_ideal, chain and dressed; one latch row at (24x8, seed 0) (cost: about 10 s per update, 3000 updates, 8 to 9 h plus its physical estimator)"),
        part3=dict(
            settling="the free nodes settle to 1 percent of a step within 5 RC = 5 C_node / M = 12 to 15 ps at (24, 8) (C 50 fF, M 0.019 to 0.021 S) against the latch's decision time of 90 to 200 ps (at |dv| 10 mV to 10 uV, pilots/) and the 400 ps cycle: the chain's omission of the settling is justified at this conductance scale by a factor 10; the comparator's kickback on the tap under 20 mV and recovered within 20 ps with the symmetric reference (the asymmetric one gave 30 percent wrong decisions)",
            offsets="the latch's nominal input-referred offset under 0.1 mV (a symmetric netlist); under Pelgrom mismatch of the input pair (A_VT 3.5 mV um, 13.7 mV per device at 1 um x 65 nm) 15 to 25 mV rms at the latch, 60 to 100 mV rms node-referred through the 1/4 attenuator, 0.2 to 0.4 of sigma_t at these N: inside the band where Part T's quenched offsets remove the critical fluctuation, so the real-offset row (a follow-up) is expected to need a per-comparator trim",
            what_enters="the chain carries the probit at sigma_t (the sampled Gaussian reference), the conductance normalization (the resistive average IS the chain's field to 1e-9 V) and the rail leak as a static field; it omits the settling (ps against the 400 ps cycle), the kickback (common mode with the symmetric reference), the latch's finite resolution (10 uV at 200 ps), the latch's offsets (zero nominal, tens of mV real) and the energy"),
        budget="two lanes (cores 2 and 5): lane A the latch row then calibration and Part 3; lane B the chain and dressed rows (minutes each) then the nine phys_ideal rows (about 2 h each); about 30 lane-hours; cut order: the third seed of phys_ideal at (8, 24) and (16, 16), the latch row's last physical estimator checkpoints",
        amendments=[])
    jdump(dec, p); print("declared", p)


def cmd_amend(a):
    p = ROOT / "declared.json"; dec = jload(p)
    dec.setdefault("amendments", []).append(dict(at=utcnow(), note=a.note)); jdump(dec, p); print("amended", len(dec["amendments"]))


def cmd_coord(a):
    jdump(dict(agent="clln_edges_rkm_physical", task="clln-edges E4 (task clln-e4-rkm-physical): the binarized Kirchhoff machine on ngspice at (24, 8), (8, 24), (16, 16); three single-thread lanes on cores 2, 5 and 24 (core 24 granted by coordinator 2026-10-29T05:38Z), CPU only",
               proc_pattern="e4_rkm_physical", updated=utcnow(), using=dict(cpu_cores=3, gpu_procs=0, gpu_note="none"), granted_to_peer=dict(cpu_cores=0, gpu_procs=0), requests_to_peer=[],
               marginal_utility="low: three lanes; yields cores 2, 5 and 24 by SIGSTOP if an effort 2 readings worker appears on them"), COORD)
    print("coord refreshed")


def cmd_status(a):
    for d in sorted((ROOT / "runs").glob("*")):
        lp = d / "log.txt"
        if lp.exists():
            lines = open(lp).read().strip().splitlines(); print(d.name, "|", lines[-1][:160])


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("data"); s.set_defaults(f=lambda a: [print(n, get_data(n)["spins"].shape) for n in (24, 8, 16)])
    s = sub.add_parser("bench"); s.add_argument("--shapes", nargs="+", default=list(SHAPES)); s.set_defaults(f=cmd_bench)
    s = sub.add_parser("declare"); s.add_argument("--force", action="store_true"); s.set_defaults(f=cmd_declare)
    s = sub.add_parser("amend"); s.add_argument("note"); s.set_defaults(f=cmd_amend)
    s = sub.add_parser("calib"); s.add_argument("--shapes", nargs="+", default=list(SHAPES)); s.add_argument("--n-dec", type=int, default=10000); s.add_argument("--out", default="calib.json"); s.set_defaults(f=cmd_calib)
    s = sub.add_parser("run"); s.add_argument("--arm", choices=ARMS, required=True); s.add_argument("--shape", choices=list(SHAPES), required=True); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--steps", type=int); s.add_argument("--tag", default=""); s.add_argument("--rate-mult", type=float); s.add_argument("--fresh", action="store_true"); s.add_argument("--noclaim", action="store_true")
    s.add_argument("--chi-every", type=int); s.add_argument("--phys-chi-every", type=int); s.add_argument("--chi-chains", type=int); s.add_argument("--chi-sweeps", type=int); s.set_defaults(f=cmd_run)
    s = sub.add_parser("lane"); s.add_argument("--rows", default=str(ROOT / "rows.txt")); s.set_defaults(f=cmd_lane)
    s = sub.add_parser("trrandom"); s.add_argument("--n-src", type=int, default=24); s.add_argument("--n-cyc", type=int, default=4000); s.add_argument("--seed", type=int, default=5); s.set_defaults(f=cmd_trrandom)
    s = sub.add_parser("part3"); s.add_argument("--n-draws", type=int, default=20); s.set_defaults(f=cmd_part3)
    s = sub.add_parser("coord"); s.set_defaults(f=cmd_coord)
    s = sub.add_parser("status"); s.set_defaults(f=cmd_status)
    a = ap.parse_args(argv); a.f(a)


if __name__ == "__main__":
    main()
