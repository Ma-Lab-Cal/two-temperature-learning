"""Task e4-circuit-foundry: Part AU's binarized Kirchhoff machine on ngspice with the IHP SG13G2 StrongARM latch (PSP 103 foundry models).

The machine, the rule, the estimators and the bookkeeping are Part AU's driver (vendor/experiments/e4_rkm_physical.py, clln-edges main
1aba3234, copied unchanged); this module replaces only what is device specific:
  the netlist of a half step:  the twin resistor network, the 50 fF node capacitances, the level-shifting dividers (r_att 1/4 to vdd) and the
                               TRRANDOM threshold behind its own divider exactly as Part AU built them, with the comparator the SG13G2
                               StrongARM latch of sg13.py (views 'hand', 'pre' (xschem), 'post' (KLayout-PEX RC)) on its own supply through
                               1 ohm and 10 pF; each latch instance may carry a frozen local-mismatch draw (sg13.draw_mismatch, the PDK's terms);
  the supply and clock:        v0 = vdd = 1.2 V (the lv devices' nominal supply), f_clk = 1 GHz (the latch resolves 1 uV within the 500 ps
                               evaluation half period, scratch/bench2.py; at 2 to 2.5 GHz it does not);
  the simulator:               ngspice 47 in batch mode with OSDI (PSP 103), binary raw output (sg13.run_deck), one thread.
Rows are written under $E4CF_RESULTS/e4_rkm_physical/runs/<id>/ by the unchanged Row class.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE / "vendor"))
os.environ.setdefault("CLLN_EDGES_RESULTS", os.environ.get("E4CF_RESULTS", str(HERE / "results_local")))

import sg13  # noqa: E402
from experiments import e4_rkm_physical as P  # noqa: E402

if not hasattr(np, "trapz"):
    np.trapz = np.trapezoid

STATE = dict(view=os.environ.get("E4CF_VIEW", "hand"), corner=os.environ.get("E4CF_CORNER", "tt"), temp=float(os.environ.get("E4CF_TEMP", "27")),
             thevenin=os.environ.get("E4CF_THEVENIN", "0") == "1")

SG13_SETTING = dict(P.SETTING)
SG13_SETTING.update(v0=1.2, f_clk=1.0e9, tstep=20e-12, strobe=0.48, read=0.98, c_load=1e-15,
                    opts="gmin=1e-12 abstol=1e-12 vntol=1e-6 reltol=1e-3 klu", opts_fine="gmin=1e-12 abstol=1e-13 vntol=1e-7 reltol=1e-4")


def half_step_netlist(W, bias_free, rows01, sigma_t, seed, S=None, latch=True, sym_ref=True, c_tap=0.0, opts=None, mismatch=None, save_extra=()):
    """Part AU's half-step netlist (vendor e4_rkm_physical.half_step_netlist) with the SG13G2 latch; `mismatch`: a sequence (N_free) of
    sg13.draw_mismatch dicts (or None entries) frozen per latch instance."""
    S = S or SG13_SETTING
    Wm = np.asarray(W, dtype=float); n_c, n_f = Wm.shape; n_cyc = rows01.shape[0]
    v0, g_leak, r, T = S["v0"], S["g_leak"], S["r_att"], 1.0 / S["f_clk"]
    opts = opts or S["opts"]
    L = [".title rkm_half_step_sg13", sg13.header(STATE["corner"], STATE["temp"]), sg13.view_subckt(STATE["view"]),
         f"VDD vdd 0 {v0}", f"VDDC vddc0 0 {v0}", f"RDDC vddc0 vddc {S['r_supply']:g}", f"CDDC vddc 0 {S['c_supply']:g}",
         f"VCLK clk 0 PULSE(0 {v0} {0.5 * T:.6g} 20p 20p {0.5 * T - 20e-12:.6g} {T:.6g})", f".options {opts} rndseed={int(seed)}"]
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
    if STATE["thevenin"]:
        # derivation D1 (exact for ideal clamped sources): every free node sees only the Thevenin equivalent of its couplings, a PWL source at
        # the conductance-weighted mean of the clamped levels it is tied to, behind 1 / G_j; the clamped sources stay in the deck unloaded
        # (their currents, and E_clamped, are then not the network's: the network's dissipation is computed from the levels instead)
        for i in range(n_c):
            L.append(f"RXP{i} cp{i} 0 1e12"); L.append(f"RXN{i} cn{i} 0 1e12")
        Vp = rows01 * v0; Vn = (1 - rows01) * v0
        for j in range(n_f):
            w = Wm[:, j]; G = float(np.abs(w).sum())
            if G == 0:
                continue
            pos = w > 0
            thp = (np.abs(w)[None] * np.where(pos[None], Vp, Vn)).sum(1) / G       # + node: + edges from cp, crossed edges from cn
            thn = (np.abs(w)[None] * np.where(pos[None], Vn, Vp)).sum(1) / G
            for nm, lv, node in (("P", thp, f"fp{j}"), ("N", thn, f"fn{j}")):
                pts = []
                for c in range(n_cyc):
                    pts += [f"{c * T:.6g} {lv[c]:.12g}", f"{(c + 1) * T - 30e-12:.6g} {lv[c]:.12g}"]
                L.append(f"VTH{nm}{j} th{nm.lower()}{j} 0 PWL({' '.join(pts)})"); L.append(f"RTH{nm}{j} th{nm.lower()}{j} {node} {1.0 / G:.12g}")
    for j in range(n_f):
        for i in (range(n_c) if not STATE["thevenin"] else ()):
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
        L.append(f"VT{j} thr{j} 0 dc {v0 / 2:.9g} TRRANDOM(2 {T:.6g} 0 {sigma_t:.9g})")
        if sym_ref:
            L.append(f"RRA{j} thr{j} ref{j} {Rt * (1 - r):.12g}"); L.append(f"RRB{j} ref{j} vdd {Rt * r:.12g}")
        else:
            L.append(f"ER{j} ref{j} 0 value={{{(1 - r) * v0:.9g} + {r:.9g} * v(thr{j})}}")
        if c_tap > 0:
            L.append(f"CT{j} tp{j} 0 {c_tap:g}"); L.append(f"CR{j} ref{j} 0 {c_tap:g}")
        if latch:
            mm = None if mismatch is None else mismatch[j]
            L.append(f"XL{j} tp{j} ref{j} clk yp{j} yn{j} vddc 0 sarm{sg13.mm_params(mm)}"); L.append(sg13.load_caps(j, f"yp{j}", f"yn{j}"))
    save = P.save_names(n_f, n_c, latch) + list(save_extra)
    L.append(".save " + " ".join(save)); L.append(f".tran {S['tstep']:g} {n_cyc * T:.6g}"); L.append(".end")
    return "\n".join(L), save


def run_tran_vectors(netlist, names):
    r, log, dt = sg13.run_deck(netlist)
    out = {n: sg13.vec(r, n) for n in names}
    out["time"] = r["time"]; out["seconds"] = dt; out["plot"] = "tran"
    return out


def install(view=None, corner=None, temp=None, thevenin=None):
    """Point Part AU's driver at the SG13G2 netlist, the batch runner and the SG13G2 setting (in place: Row and PhysicalRKM read the
    module-level SETTING as their default argument value, so the dict is updated, not rebound)."""
    if view:
        STATE["view"] = view
    if corner:
        STATE["corner"] = corner
    if temp is not None:
        STATE["temp"] = float(temp)
    if thevenin is not None:
        STATE["thevenin"] = bool(thevenin)
    P.SETTING.update(SG13_SETTING)
    P.half_step_netlist = half_step_netlist
    P.run_tran_vectors = run_tran_vectors
    return P
