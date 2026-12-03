"""Supplementary figure si_heat_theory: the heat-flow theory on planted data. Writes figures/out_v7/si_heat_theory.pdf.
"""
import json
import os

import numpy as np

import style_si34 as S

NAME = "si_heat_theory"
D = str(S.NEW / "e4_heat_theory")
L_Q = "Heat per sweep (start = 1)"
PW, PH = 60.0, 52.0
BOX = (12.0, 9.5, 2.5, 3.0)


def J(name):
    return json.load(open(os.path.join(D, name)))


def panel_a(ax):
    rows = [r for r in J("scan_lg.json") if r["kind"] == "gauss" and r["law"] == "probit" and r["pts"] and r["tau"] != 1.0]
    cols = {0.5: S.tau_color(0.5), 2.0: S.tau_color(2.0), 8.0: S.tau_color(8.0)}
    for r in sorted(rows, key=lambda r: r["tau"]):
        c = cols.get(r["tau"], S.GRAY)
        p = sorted(r["pts"], key=lambda q: q["e"])
        p = [q for q in p if q["q_v"] < 0.99 and q["q_h"] < 0.99]
        e = np.array([q["e"] for q in p])
        ax.plot(e, [q["Qrel_th"] for q in p], "-", color=c, lw=S.LW, zorder=2)
        ax.plot(e, [q["Qrel_first"] for q in p], "--", color=c, lw=0.7, zorder=2)
        ax.plot(e, [q["Qrel_sim"] for q in p], "o", color=c, ms=2.6, mec="white", mew=0.3, zorder=3,
                label=r"$\tau=%g$" % r["tau"])
    ax.plot([], [], "-", color="k", lw=S.LW, label="Closed theory")
    ax.plot([], [], "--", color="k", lw=0.7, label="First order")
    ax.set_xlabel(r"Learned order $e$")
    ax.set_ylabel(L_Q)
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1.05)
    ax.legend(loc="upper right", fontsize=S.FS_LEGEND)


def panel_b(ax):
    summ = J("kink_summary.json")
    cols = {49: S.GRAY_LIGHT, 196: S.GRAY, 784: S.INK}
    for nv, f in ((49, "kink_49.json"), (196, "kink_196.json"), (784, "kink_784.json")):
        rs = J(f)
        w = np.array([o["w_eff"] for o in rs[1:]])
        q = np.array([o["Q"] / rs[0]["Q"] for o in rs[1:]])
        ax.plot(w, q, "o-", color=cols[nv], ms=2.0, lw=0.8, label=r"$N_v=%d$" % nv)
        s = summ["%dx%d" % (nv, 4 * nv)]
        ax.plot([s["chi_peak_w"]], [np.interp(s["chi_peak_w"], w, q)], "^", color=cols[nv], ms=4.2, mec="k", mew=0.4, zorder=5)
    wc = summ["196x784"]["w_c_LG"]
    ax.axvline(wc, color="k", lw=0.5, ls=(0, (1, 1.5)))
    ax.text(wc - 0.006, 0.62, r"$w_{\rm c}=%.3f$" % wc, rotation=90, fontsize=S.FS_LEGEND, ha="right", va="bottom")
    ax.set_xlim(0.95, 1.45)
    ax.set_ylim(0.1, 1.04)
    ax.set_xlabel(S.L_WEFF)
    ax.set_ylabel(L_Q)
    ax.plot([], [], "^", color="w", mec="k", mew=0.4, ms=4.2, label=r"$\chi$ peak")
    ax.legend(loc="lower left", fontsize=S.FS_LEGEND, bbox_to_anchor=(0.0, 0.0))


def panel_c(ax):
    rows = J("steps2.json")
    for law, mk, col in (("probit", "o", S.PROBIT), ("logistic", "s", S.LOGISTIC)):
        pts = [o for o in rows if o["law"] == law and o.get("Qrel_th") is not None and o["Qrel"] < 0.999]
        crit = [o for o in pts if o["ws"][1] == 1.5 and o["ws"][2] == 0 and o["ws"][1:] == [1.5, 0]]
        ok = [o for o in pts if o not in crit]
        ax.plot([o["Qrel_th"] for o in ok], [o["Qrel"] for o in ok], mk, color=col, ms=2.6, mec="white", mew=0.3, label=law.capitalize())
        ax.plot([o["Qrel_th"] for o in crit], [o["Qrel"] for o in crit], mk, mfc="none", color=col, ms=3.4, mew=0.7)
    ax.plot([0, 0.8], [0, 0.8], "k-", lw=0.5)
    ax.set_xlim(0.1, 0.75)
    ax.set_ylim(0.1, 0.75)
    ax.set_xlabel("Heat per sweep, theory (start = 1)")
    ax.set_ylabel("Heat per sweep, sampled (start = 1)")
    ax.plot([], [], "o", mfc="none", color="k", ms=3.4, mew=0.7, label="At a critical point")
    ax.legend(loc="upper left", fontsize=S.FS_LEGEND)


def main():
    w = []
    for p, f in (("a", panel_a), ("b", panel_b), ("c", panel_c)):
        fig, ax = S.panel(PW, PH, BOX)
        f(ax)
        w += S.save_panel(fig, "si_ht_" + p)
    S.val(NAME, "predicted w_c on tau = sqrt(r), 196 x 784", J("kink_summary.json")["196x784"]["w_c_LG"],
          "data/new/e4_heat_theory/kink_summary.json (196x784.w_c_LG)", "%.3f")
    S.dump_numbers(NAME)
    S.assemble(NAME, S.W_DOUBLE, PH, [("si_ht_a", 0, 0), ("si_ht_b", 60, 0), ("si_ht_c", 120, 0)],
               [("a", 0.5, 0.5), ("b", 60.5, 0.5), ("c", 120.5, 0.5)])
    return w


if __name__ == "__main__":
    main()
