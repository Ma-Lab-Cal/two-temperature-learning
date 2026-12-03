"""Supplementary figure si_blind: predicted against simulated values for the RKMs, with the frozen theory predictor
(data/new/e4_fig5/final_predictor_rkm.json). Panels: a chi_v and chi_h; b w* and w_c; c sigma_0; d k_e. Writes figures/out_v7/si_blind.pdf.
"""
import json

import numpy as np
from matplotlib.lines import Line2D

import style_final_panels as V

NAME = "si_blind"
SRC = "data/new/e4_fig5/final_predictor_rkm.json"
W, H = 88.0, 78.0
CW, CH = 44.0, 37.0
PLOT = dict(left=10.5, bottom=8.0, right=2.0, top=4.0)
COL = V.CIRCUIT
PANELS = [("a", [("chi_v", r"$\chi_v$", "o"), ("chi_h", r"$\chi_h$", "s")], r"peak $\chi$", (2.0, 12.0), [2, 3, 5, 10]),
          ("b", [("w_peak", r"$w^*$", "o"), ("w_kink", r"$w_{\rm c}$", "^")], "coupling", (0.98, 1.18), [1.0, 1.05, 1.1, 1.15]),
          ("c", [("sigma0", r"$\sigma_0$", "o")], r"$\sigma_0$", (0.007, 0.028), [0.01, 0.02]),
          ("d", [("k_e", r"$k_e$", "o")], r"$k_e$", (1.45, 1.8), [1.5, 1.6, 1.7])]
ALLQ = ["chi_v", "chi_h", "ratio", "step_peak", "w_peak", "w_kink", "sigma0", "k_e"]


def stats(M, q):
    sel = [m for m in M.values() if q in m["q"]]
    P = np.array([m["q"][q]["pred"] for m in sel], float)
    Y = np.array([m["q"][q]["meas"] for m in sel], float)
    ape = np.abs(P - Y) / Y
    ly, lp = np.log(Y), np.log(P)
    r2 = 1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2)
    return dict(n=int(len(P)), mape=float(100 * ape.mean()), median_ape=float(100 * np.median(ape)), max_ape=float(100 * ape.max()),
                r2_log=float(r2), within10=int((ape <= 0.10).sum()))


def panel(spec, M):
    letter, qs, lab, (lo, hi), ticks = spec
    fig, ax = V.panel(CW, CH, letter=letter, **PLOT)
    t = np.geomspace(lo, hi, 50)
    ax.fill_between(t, t / 1.1, t * 1.1, color=V.BAND, lw=0, zorder=0)
    ax.plot(t, t, color=V.BLACK, lw=V.LW_GUIDE, zorder=1)
    for q, ql, mk in qs:
        for m in M.values():
            if q in m["q"]:
                ax.plot(m["q"][q]["pred"], m["q"][q]["meas"], mk, ms=V.MS - 0.9, mfc=COL if mk == "o" else "white", mec=COL, mew=0.5, alpha=0.9, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    V.log_axis(ax.xaxis, ticks)
    V.log_axis(ax.yaxis, ticks)
    ax.set_xlabel("Predicted " + lab, labelpad=1.0)
    ax.set_ylabel("Simulated " + lab, labelpad=1.0)
    lines = []
    for q, ql, mk in qs:
        s = stats(M, q)
        lines.append(("%s: " % ql if len(qs) > 1 else "") + "MAPE %s%%" % V.val(NAME, "MAPE printed, %s, all RKMs (n %d)" % (q, s["n"]), s["mape"], SRC, "%.1f"))
    V.text(ax, 0.04, 0.96, "\n".join(lines), ha="left", va="top", transform=ax.transAxes, size=V.FS_NOTE, linespacing=1.15)
    if len(qs) > 1:
        hd = [Line2D([], [], ls="", marker=mk, ms=V.MS - 0.9, mfc=COL if mk == "o" else "white", mec=COL, mew=0.5, label=ql) for q, ql, mk in qs]
        ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.77), handletextpad=0.1, borderaxespad=0.2, labelspacing=0.15)
    return V.save_panel(fig, NAME + "_" + letter)


def main():
    M = V.load_json(V.NEW / "e4_fig5" / "final_predictor_rkm.json")["machines"]
    paths = [panel(s, M) for s in PANELS]
    V.assemble(NAME, W, H, [(p, (i % 2) * CW, 2.0 + (i // 2) * CH) for i, p in enumerate(paths)])
    table = {q: stats(M, q) for q in ALLQ}
    rows = [r for r in V.NUMS if r["figure"] == NAME]
    json.dump(dict(source=SRC, stats=table, numbers=rows), open(V.HERE / "_numbers" / f"{NAME}.json", "w"), indent=1)
    for q in ALLQ:
        s = table[q]
        print("%-9s n %d  MAPE %5.2f%%  medAPE %5.2f%%  maxAPE %5.2f%%  R2log %.4f  within10 %d/%d" % (q, s["n"], s["mape"], s["median_ape"], s["max_ape"],
                                                                                                  s["r2_log"], s["within10"], s["n"]))


if __name__ == "__main__":
    main()
