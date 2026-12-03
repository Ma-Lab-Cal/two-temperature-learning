"""Fig. 2 (saved as fig3_ownsize): what sets the transition and how the fluctuation is shared between the layers.
Data set chosen by fig_dataset.py (default data/v8_logistic). Writes figures/out_v7/fig3_ownsize.pdf.
"""
import numpy as np
from matplotlib.lines import Line2D

import style_final as S
import style_uniform  # noqa: F401  (uniform text sizes)
import fig_runex_data as R
import fig_dataset as D

NAME = "fig3_ownsize"
PAGE_H = 56
BOXES = {"a": (0, 0, 64, 56), "b": (64, 0, 56, 56), "c": (120, 0, 60, 56)}
AX = {"a": (14, 4, 46, 40), "b": (14, 4, 38, 40), "c": (15, 4, 40, 40)}   # axes (left, top, w, h) mm inside each panel canvas
PREFIX = "fig3x"
LET = {"a": "a", "b": "b", "c": "c"}    # panel letters used in the number log (e, f, g in the merged Fig. 2)
ARMS = [("rbm_y0p25", 0.5), ("rbm_y1", 2.0), ("rbm_y4", 8.0)]


def tau_col(t):
    return {0.5: S.V6.TAU_CMAP(0.25), 2.0: S.V6.TAU_CMAP(0.6), 8.0: S.V6.TAU_CMAP(1.0)}[t]


def panel_a():
    fig = S.panel_fig(*BOXES["a"][2:])
    ax = S.box(S.ax_mm(fig, *AX["a"]))
    g = np.linspace(0.3, 3.2, 300)
    for arm, tau in ARMS:
        E = R.seeds(arm)
        for key, ls in (("mv", "-"), ("mh", S.DASH)):
            Y = []
            for r in E:
                o = np.argsort(r["gain"])
                Y.append(np.interp(g, r["gain"][o], r[key][o]))
            ax.plot(g, np.mean(Y, 0), color=tau_col(tau), ls=ls)
        # gain at which the visible alignment reaches half its value at gain 2 (logged, not printed)
        mv = np.mean([np.interp(g, r["gain"][np.argsort(r["gain"])], r["mv"][np.argsort(r["gain"])]) for r in E], 0)
        half = float(g[np.argmax(mv > 0.5 * np.interp(2.0, g, mv))])
        S.val(NAME, LET["a"] + ": gain where visible alignment reaches half its value at gain 2, tau=%s (not printed)" % S.tau_label(tau), half,
              R.SRC_TXT.replace("<run>", f"mnist14_{arm}_nh784_s*"), "%.2f")
    ax.axvline(1.0, color=S.AXIS, lw=0.6, ls=S.DASH)
    ax.set_xlim(0.3, 3.0)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"Loop gain $K_hK_v$")
    ax.set_ylabel(r"Alignment $|m|$")
    h = [Line2D([], [], color=tau_col(t), label=r"$\tau=%s$" % S.tau_label(t)) for _, t in ARMS]
    h += [Line2D([], [], color=S.AXIS, ls="-", label="Visible"), Line2D([], [], color=S.AXIS, ls=S.DASH, label="Hidden")]
    ax.legend(handles=h, loc="lower right", handlelength=1.8, borderaxespad=0.3, labelspacing=0.2)
    return S.save_panel(fig, PREFIX + "_a")


def panel_b():
    fig = S.panel_fig(*BOXES["b"][2:])
    ax = S.box(S.ax_mm(fig, *AX["b"]))
    C = [c for c in S.general2t_curves() if c["nv"] == 196 and c["nh"] == 784 and not c["name"].endswith("_slow")]   # normal-rate rows only
    for t in sorted({c["tau"] for c in C}):
        rows = [c for c in C if c["tau"] == t]
        q = np.array([c["ph"] / c["pv"] for c in rows])
        ax.plot([t] * len(q), q, "o", ms=3.0, mfc="white", mec=S.INK, mew=0.6, zorder=4)
        S.val(NAME, LET["b"] + ": chi_h/chi_v at tau=%s, %d seeds (mean, min, max)" % (S.tau_label(t), len(q)), "%.3f (%.3f to %.3f)" % (q.mean(), q.min(), q.max()),
              D.rel(D.DATA / "general2t_curves.json") + " (mnist14_*_nh784_s*, max chih / max chiv over weff < 1.9)", "%s")
    tt = np.array([0.35, 12])
    ax.plot(tt, tt, color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.axvline(2.0, color=S.GRAY_LIGHT, lw=0.6, zorder=0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.35, 12)
    ax.set_ylim(0.35, 12)
    ticks = [1 / 2, 1, 2, 4, 8]
    S.log_axis(ax.xaxis, ticks, ["1/2", "1", "2", "4", "8"])
    S.log_axis(ax.yaxis, ticks, ["1/2", "1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel(S.L_TAU)
    ax.set_ylabel(r"Peak ratio $\chi_h/\chi_v$")
    ax.text(4.6, 7.6, r"$\chi_h/\chi_v=\tau$", ha="right", va="center", fontsize=S.FS_NOTE)
    ax.text(2.15, 0.42, r"$\tau=\sqrt{r}$", ha="left", va="bottom", fontsize=S.FS_NOTE, color=S.GRAY)
    return S.save_panel(fig, PREFIX + "_b")


def panel_c():
    fig = S.panel_fig(*BOXES["c"][2:])
    ax = S.box(S.ax_mm(fig, *AX["c"]))
    M = S.load_json(D.OWN)["machines"]
    keys = D.own_keys(M)
    src_own = D.rel(D.OWN)
    cs = []
    # horizontal offsets (factor on N) so that points at the same layer size do not hide each other
    OFF = {((196, 196), "v"): 0.75, ((196, 196), "h"): 0.85, ((784, 196), "h"): 0.96, ((196, 784), "v"): 1.09,
           ((196, 3136), "v"): 1.23, ((196, 784), "h"): 0.93, ((784, 196), "v"): 1.08, ((196, 3136), "h"): 1.0}
    for k in keys:
        m = M[k]
        swap = m["n_v"] > m["n_h"]
        for lay, N, chi, se in (("v", m["n_v"], m["chi_v"], m.get("log_se_v") or 0), ("h", m["n_h"], m["chi_h"], m.get("log_se_h") or 0)):
            other = m["n_h"] if lay == "v" else m["n_v"]
            col = S.GRAY if N == other else (S.COLD if N > other else S.HOT)      # on tau = sqrt r the larger layer is the colder one
            mk = "s" if lay == "v" else "h"
            ax.errorbar(N * OFF[((m["n_v"], m["n_h"]), lay)], chi, yerr=[[chi * (1 - np.exp(-se))], [chi * (np.exp(se) - 1)]], fmt=mk, ms=3.6 if mk == "h" else 3.2,
                        mfc="white" if swap else col, mec=col, mew=0.8, ecolor=col, elinewidth=0.5, capsize=0, zorder=4)
            cs.append(chi / np.sqrt(N))
            S.val(NAME, LET["c"] + ": peak chi_%s, N_v=%d N_h=%d (plotted)" % (lay, m["n_v"], m["n_h"]), chi, src_own + " machines['%s']" % k, "%.2f")
    c0 = float(np.mean(cs))
    S.val(NAME, LET["c"] + ": prefactor of the dashed sqrt(N) law (mean chi/sqrt(N) over the 8 points)", c0, src_own, "%.3f")
    n = np.array([120, 5000])
    ax.plot(n, c0 * np.sqrt(n), color=S.AXIS, lw=0.6, ls=S.DASH, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(120, 5000)
    ax.set_ylim(2.5, 30)
    S.log_axis(ax.xaxis, [196, 784, 3136], ["196", "784", "3136"])
    S.log_axis(ax.yaxis, [3, 10, 30], ["3", "10", "30"])
    ax.minorticks_off()
    ax.set_xlabel(r"Layer size $N$")
    ax.set_ylabel(r"Peak fluctuation $\chi$")
    ax.text(3600, c0 * np.sqrt(3600) * 1.25, r"$\propto\sqrt{N}$", fontsize=S.FS_NOTE, ha="right", va="bottom")
    h = [Line2D([], [], ls="", marker="s", ms=3.2, mfc=S.AXIS, mec=S.AXIS, label="Visible"),
         Line2D([], [], ls="", marker="h", ms=3.6, mfc=S.AXIS, mec=S.AXIS, label="Hidden"),
         Line2D([], [], ls="", marker="s", ms=3.2, mfc="white", mec=S.AXIS, mew=0.8, label="Swapped sizes")]
    ax.legend(handles=h, loc="upper left", handletextpad=0.2, borderaxespad=0.3, labelspacing=0.2)
    return S.save_panel(fig, PREFIX + "_c")


def main():
    S.val(NAME, "data set: %s, %s noise law" % (D.rel(D.DATA), D.LAW), D.rel(D.DATA), D.rel(D.DATA), "%s")
    w = panel_a() + panel_b() + panel_c()
    S.assemble(NAME, S.PAGE_W, PAGE_H, [(f"fig3x_{p}", BOXES[p][0], BOXES[p][1], p) for p in "abc"])
    S.dump_numbers(NAME, {NAME})
    return w


if __name__ == "__main__":
    D.from_argv()
    main()
