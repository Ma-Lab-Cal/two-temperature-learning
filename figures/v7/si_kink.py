"""Supplementary figure si_kink: the kink of the heat flow across machines. Writes figures/out_v7/si_kink.pdf.
"""
import numpy as np
from matplotlib.lines import Line2D

import style_final_panels as V

NAME = "si_kink"
SRC = "data/new/e4_heat_theory/"
W, H = 120.0, 50.0
CANVAS = {"a": ((60, 50), (0, 0)), "b": ((60, 50), (60, 0))}
PLOT = dict(left=12.0, bottom=8.0, right=2.0, top=5.5)
CLS = [("paper", "RKM", V.CIRCUIT, "D"), ("rbm_y1", r"$\tau=\sqrt{r}$", V.INK, "o"), ("rbm_y0p25", r"$\tau=\sqrt{r}/4$", V.tau_color(0.5), "v"),
       ("rbm_y4", r"$\tau=4\sqrt{r}$", V.tau_color(8.0), "^")]


def main():
    G = V.load_json(V.NEW / "e4_heat_theory" / "grid_kink.json")
    figa, a = V.panel(*CANVAS["a"][0], letter="a", **PLOT)
    figb, b = V.panel(*CANVAS["b"][0], letter="b", **PLOT)
    rng = np.random.default_rng(1)          # the jitter of the v6 figure
    for i, (arm, lab, col, mk) in enumerate(CLS):
        rows = [g for g in G if g["arm"] == arm]
        for g in rows:
            jx = i + rng.uniform(-0.18, 0.18)
            a.plot(jx, g["kink"], mk, ms=V.MS - 0.4, mfc=col if g["nv"] == 196 else "white", mec=col, mew=0.6, zorder=3)
            b.plot(jx, g["chi_peak_w"] - g["kink"], mk, ms=V.MS - 0.4, mfc=col if g["nv"] == 196 else "white", mec=col, mew=0.6, zorder=3)
        k = np.array([g["kink"] for g in rows])
        a.errorbar([i + 0.33], [k.mean()], yerr=[k.std(ddof=1)], fmt="_", ms=6, mec=V.BLACK, mew=1.0, ecolor=V.BLACK, elinewidth=0.7, capsize=1.2, zorder=4)
        wc = rows[0]["w_c_pred"]
        a.plot([i - 0.35, i + 0.35], [wc, wc], color=V.BLACK, lw=V.LW_GUIDE, ls=V.DASH, zorder=2)
        V.val(NAME, "kink mean, %s; plotted, not printed" % arm, "%.3f +- %.3f (n %d)" % (k.mean(), k.std(ddof=1), len(k)), SRC + "grid_kink.json (kink by arm)", "%s")
        V.val(NAME, "predicted w_c, %s; plotted, not printed" % arm, wc, SRC + "grid_kink.json (w_c_pred)", "%.3f")
    for ax in (a, b):
        ax.set_xticks(range(4))
        ax.set_xticklabels([c[1] for c in CLS])
        ax.set_xlim(-0.6, 3.6)
    a.set_ylabel(r"Kink of the heat flow ($w_{\rm eff}$)")
    a.set_ylim(0.98, 1.24)
    hd = [Line2D([], [], ls="", marker="o", ms=V.MS - 0.4, mfc=V.GRAY, mec=V.GRAY, label=r"$N_v=196$"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.4, mfc="white", mec=V.GRAY, mew=0.6, label=r"$N_v=49$"),
          Line2D([], [], color=V.BLACK, lw=V.LW_GUIDE, ls=V.DASH, label=r"Predicted $w_{\rm c}$"),
          Line2D([], [], ls="", marker="_", ms=6, mec=V.BLACK, mew=1.0, label="Mean, s.d.")]
    a.legend(handles=hd, loc="upper left", ncol=2, columnspacing=0.8, fontsize=V.FS_MIN, handletextpad=0.4, borderaxespad=0.1, labelspacing=0.2)
    b.axhline(0, color=V.BLACK, lw=V.LW_GUIDE)
    b.set_ylim(-0.02, 0.18)
    b.set_yticks([0, 0.05, 0.1, 0.15])
    b.set_ylabel(r"$w_{\rm eff}$ at $\chi_v$ peak $-$ kink")
    d = np.array([g["chi_peak_w"] - g["kink"] for g in G])
    V.text(b, 0.03, 0.96, "Peak after kink: %s of %s" % (V.val(NAME, "machines with the peak after the kink", int((d > 0).sum()), SRC + "grid_kink.json", "%d"),
                                                         V.val(NAME, "machines", len(G), SRC + "grid_kink.json", "%d")),
           ha="left", va="top", transform=b.transAxes, size=V.FS_NOTE)
    pa, pb = V.save_panel(figa, NAME + "_a"), V.save_panel(figb, NAME + "_b")
    V.assemble(NAME, W, H, [(pa, *CANVAS["a"][1]), (pb, *CANVAS["b"][1])])


if __name__ == "__main__":
    main()
