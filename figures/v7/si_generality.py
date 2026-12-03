"""Supplementary figure si_generality: the two-temperature grid and the RKM wiring temperatures. Writes figures/out_v7/si_generality.pdf.
"""
import math
from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D

import style_si34 as S

NAME = "si_generality"
SRC_CURV = "data/v52/general2t_curves.json"
SRC_M28 = "data/v52/m28_peaks.json"
SRC_WT = "data/new/e4_rkm_part3/wired_tau.json (init_draws.tau_mean)"
PW, PH = 90.0, 60.0
BOX = (12.0, 9.5, 2.5, 3.0)
MK = {49: ("o", "7 x 7 MNIST"), 196: ("s", "14 x 14 MNIST")}


def peaks_all():
    """Peaks of every row of general2t_curves.json, the circuit arm included."""
    R = S.load_json(S.DATA / "general2t_curves.json")["runs"]
    out = []
    for c in R.values():
        arr = lambda k: np.array([np.nan if x is None else x for x in c[k]], float)
        w, cv, ch = arr("weff"), arr("chiv"), arr("chih")
        ok = np.isfinite(w) & (w < 1.9)
        out.append(dict(nv=c["nv"], nh=c["nh"], tau=c["tau"], arm=c["arm"], pv=float(np.nanmax(cv[ok])), ph=float(np.nanmax(ch[ok]))))
    return out


def panel_a():
    fig, a = S.panel(PW, PH, BOX)
    G = defaultdict(list)
    for p in peaks_all():
        G[(p["arm"], p["nv"], p["nh"], p["tau"])].append(p["ph"] / p["pv"])
    wt = S.load_json(S.NEW / "e4_rkm_part3" / "wired_tau.json")["init_draws"]
    t = np.geomspace(0.2, 20, 10)
    a.plot(t, t, color=S.INK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    n = defaultdict(int)
    for (arm, nv, nh, tau), v in sorted(G.items()):
        mu, sd = float(np.mean(v)), float(np.std(v))
        mk = MK[nv][0]
        if arm == "paper":
            key = "%d_%d" % (nv, nh)
            x = wt[key]["tau_mean"] if key in wt else tau
            x *= 1.12
            kw = dict(marker="D", ms=S.MS - 0.5, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW)
            n["circuit"] += 1
        elif arm == "rbm_1t":
            x = tau
            kw = dict(marker=mk, ms=S.MS - 0.3, mfc="white", mec=S.GRAY, mew=0.6)
            n["1t"] += 1
        else:
            x = tau
            kw = dict(marker=mk, ms=S.MS - 0.3, mfc=S.INK, mec=S.BLACK, mew=S.MEW)
            n["2t"] += 1
        a.errorbar([x], [mu], yerr=[sd], ls="", ecolor=kw["mec"], elinewidth=0.5, capsize=0.8, zorder=6 if arm == "paper" else 4, **kw)
        S.val(NAME, "a: chi_h/chi_v, %s %dx%d tau %.3g (mean of %d, not printed)" % (arm, nv, nh, x, len(v)), mu, SRC_CURV)
    for k, v in n.items():
        S.val(NAME, "a: machines (shapes x temperatures), %s (not printed)" % k, v, SRC_CURV, "%d")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(0.2, 20)
    a.set_ylim(0.2, 20)
    S.log_axis(a.xaxis, [0.25, 1, 4, 16], ["1/4", "1", "4", "16"])
    S.log_axis(a.yaxis, [0.25, 1, 4, 16], ["1/4", "1", "4", "16"])
    a.set_xlabel(S.L_TAU)
    a.set_ylabel(r"Hidden / visible peak, $\chi_h/\chi_v$")
    a.text(12, 9.0, r"$\chi_h/\chi_v=\tau$", ha="right", va="bottom", fontsize=S.FS_NOTE, rotation=37)
    h = [Line2D([], [], ls="", marker="o", ms=S.MS - 0.3, mfc=S.INK, mec=S.BLACK, mew=S.MEW, label="7 x 7 MNIST"),
         Line2D([], [], ls="", marker="s", ms=S.MS - 0.3, mfc=S.INK, mec=S.BLACK, mew=S.MEW, label="14 x 14 MNIST"),
         Line2D([], [], ls="", marker="o", ms=S.MS - 0.3, mfc="white", mec=S.GRAY, mew=0.6, label="One temperature"),
         Line2D([], [], ls="", marker="D", ms=S.MS - 0.5, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, label="RKM")]
    a.legend(handles=h, loc="upper left", fontsize=S.FS_LEGEND, handletextpad=0.1, labelspacing=0.2)
    return S.save_panel(fig, "si_gen_a")


def panel_b():
    fig, b = S.panel(PW, PH, BOX)
    C = S.general2t_curves()
    m28 = S.load_json(S.DATA / "m28_peaks.json")["runs"]
    P = [dict(nv=r["nv"], nh=r["nh"], arm=r["arm"], pv=r["pv"], ph=r["ph"]) for r in C if r["arm"] in ("rbm_y1", "rbm_1t")]
    P += [dict(nv=784, nh=196, arm=arm, pv=m28[arm]["chiv"], ph=m28[arm]["chih"]) for arm in ("rbm_y1", "rbm_1t")]
    line = [p for p in P if p["arm"] == "rbm_y1"]
    X = np.log([n for p in line for n in (p["nv"], p["nh"])])
    Y = np.log([v for p in line for v in (p["pv"], p["ph"])])
    k, c0 = np.polyfit(X, Y, 1)
    S.val(NAME, "b: layer peaks in the fit (not printed)", len(Y), SRC_CURV + " + " + SRC_M28, "%d")
    xx = np.array([35, 1100])
    b.plot(xx, math.exp(c0) * xx ** k, color=S.INK, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    for p in P:
        on = p["arm"] == "rbm_y1"
        for lay, nn, pk in (("v", p["nv"], p["pv"]), ("h", p["nh"], p["ph"])):
            mk, ms = ("s", S.MS) if lay == "v" else ("h", S.MS_HEX)
            if on:
                col = S.COLD if (lay == "h") == (p["nh"] >= p["nv"]) else S.HOT
                if p["nh"] == p["nv"]:
                    col = S.GRAY_LIGHT
                kw = dict(mfc=col, mec=S.BLACK, mew=S.MEW)
            else:
                kw = dict(mfc="white", mec=S.GRAY, mew=0.5)
            b.plot(nn * (1.0 if on else 1.13), pk, mk, ms=ms, zorder=4 if on else 3, **kw)
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(35, 1300)
    b.set_ylim(1.2, 14)
    S.log_axis(b.xaxis, [49, 196, 784])
    S.log_axis(b.yaxis, [2, 4, 8])
    b.set_xlabel(r"The layer's own size $N_\ell$")
    b.set_ylabel(r"Peak fluctuation $\chi$")
    kk = S.val(NAME, "b: fitted slope (printed)", k, SRC_CURV + " + " + SRC_M28 + " (log-log fit)")
    b.text(0.05, 0.95, r"$\chi\propto N_\ell^{\,%s}$" % kk, ha="left", va="top", transform=b.transAxes, fontsize=S.FS_NOTE)
    h = [Line2D([], [], ls="", marker="s", ms=S.MS, mfc=S.HOT, mec=S.BLACK, mew=S.MEW, label="Hotter layer"),
         Line2D([], [], ls="", marker="h", ms=S.MS_HEX, mfc=S.COLD, mec=S.BLACK, mew=S.MEW, label="Colder layer"),
         Line2D([], [], ls="", marker="s", ms=S.MS, mfc=S.GRAY_LIGHT, mec=S.BLACK, mew=S.MEW, label="Equal sizes"),
         Line2D([], [], ls="", marker="s", ms=S.MS, mfc="white", mec=S.GRAY, mew=0.5, label="One temperature")]
    b.legend(handles=h, loc="lower right", fontsize=S.FS_LEGEND, handletextpad=0.1, labelspacing=0.2)
    return S.save_panel(fig, "si_gen_b")


def main():
    w = panel_a() + panel_b()
    S.dump_numbers(NAME)
    S.assemble(NAME, S.W_DOUBLE, PH, [("si_gen_a", 0, 0), ("si_gen_b", PW, 0)], [("a", 0.5, 0.5), ("b", PW + 0.5, 0.5)])
    return w


if __name__ == "__main__":
    main()
