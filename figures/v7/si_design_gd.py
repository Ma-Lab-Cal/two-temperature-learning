"""Supplementary figure si_design_gd: gradient-based noise design of the RKM returns the rule.
  a  predicted comparator energy to the first onset, relative to the default, against the noise scaling factor c at three temperature ratios
  b  predicted against estimated energy to onset (simulated onset update times c) for the default and the rule on two RKMs
Data: data/design_gd/{gd_theory,sim_rows}.json (objective and descent in code/design_gd/gd.py). Writes figures/out_v7/si_design_gd.pdf.
"""
import json
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.lines import Line2D

import style_final_panels as V

NAME = "si_design_gd"
HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data" / "design_gd"
W, H = 130.0, 54.0
CANVAS = {"a": ((74, 54), (0, 0)), "b": ((56, 54), (74, 0))}
PLOT = dict(left=12.0, bottom=9.5, right=2.0, top=5.5)


def main():
    T = json.load(open(DATA / "gd_theory.json"))
    R = json.load(open(DATA / "sim_rows.json"))
    s0, g, cs, ce = T["s0"], T["gamma"], T["c_star"], T["c_edge"]

    def E(c, y):
        return c * (y + 1 / y) / 2 * (c ** -0.5 - s0) * c ** -g / (1 - s0)

    figa, a = V.panel(*CANVAS["a"][0], letter="a", left=12.0, bottom=9.5, right=14.0, top=5.5)
    figb, b = V.panel(*CANVAS["b"][0], letter="b", **PLOT)

    cc, yy = np.meshgrid(np.linspace(0.6, ce, 300), np.exp(np.linspace(np.log(0.4), np.log(2.5), 300)))
    ee = E(cc, yy)
    lev = np.arange(0.6, 2.01, 0.1)
    cf = a.contourf(cc, 2 * yy, ee, levels=lev, cmap="viridis", extend="both")
    cl = a.contour(cc, 2 * yy, ee, levels=[1.0, 1.2, 1.5], colors="white", linewidths=V.LW_THIN, alpha=0.8)
    a.clabel(cl, fmt="%.1f", fontsize=V.FS_MIN, inline_spacing=1.5, manual=[(1.25, 1.2), (1.6, 0.95), (2.0, 0.92)])
    a.axvspan(ce, 2.6, color=V.BAND, lw=0, zorder=2)
    V.text(a, 0.985, 0.5, "Too little noise", ha="right", va="center", transform=a.transAxes, size=V.FS_MIN, color=V.GRAY, rotation=90)
    p = np.array(T["path"])
    a.plot(p[:, 0], 2 * p[:, 1], "-", color="white", lw=V.LW, zorder=3)
    a.plot(p[0, 0], 2 * p[0, 1], "o", ms=V.MS_SMALL, mfc="white", mec="white", zorder=4)
    V.text(a, p[0, 0] + 0.05, 2 * p[0, 1] + 0.25, "Gradient descent", size=V.FS_MIN, color="white", va="bottom")
    a.plot(1, 2, "o", ms=V.MS, mfc=V.GRAY, mec="white", mew=V.MEW, zorder=5)
    V.text(a, 0.97, 1.82, "Default", size=V.FS_MIN, color="white", ha="right", va="top")
    a.plot(cs, 2, "D", ms=V.MS, mfc=V.CIRCUIT, mec="white", mew=V.MEW, zorder=5)
    V.text(a, cs - 0.06, 1.82, "Rule $c^*$", size=V.FS_MIN, color="white", ha="right", va="top")
    a.set_yscale("log")
    a.set_xlim(0.6, 2.6)
    a.set_ylim(0.8, 5.0)
    a.set_xticks([1, 1.5, 2, 2.5])
    a.set_yticks([1, 2, 4])
    a.set_yticklabels(["1", "2", "4"])
    a.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xlabel("Noise reduced by factor $c$")
    a.set_ylabel(r"Temperature ratio $\tau$")
    pos = a.get_position()
    cax = figa.add_axes([pos.x1 + 0.025, pos.y0, 0.03, pos.height])
    cb = figa.colorbar(cf, cax=cax, ticks=[0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
    cb.set_label("Energy to onset (default = 1)", fontsize=V.FS_LABEL)
    cb.ax.tick_params(labelsize=V.FS_TICK, length=1.5, width=0.4, pad=1)
    cb.outline.set_linewidth(0.45)
    V.val(NAME, "a: rule c*", cs, "data/design_gd/gd_theory.json (c_star)", "%.3f")
    V.val(NAME, "a: predicted energy to onset at the rule", T["E_rule"], "data/design_gd/gd_theory.json (E_rule)", "%.3f")

    d = {}
    for r in R:
        d.setdefault(r["seed"], {})["rule" if r["c"] > 1.01 else "def"] = r
    b.plot([0.55, 1.15], [0.55, 1.15], ls="--", color=V.BLACK, lw=V.LW_GUIDE)
    b.plot(1, 1, "o", ms=V.MS, mfc=V.GRAY, mec="white", mew=V.MEW, zorder=4)
    for sd, v in sorted(d.items()):
        meas = v["rule"]["c"] * v["rule"]["onset"] / v["def"]["onset"]
        pr = E(v["rule"]["c"], 1.0)
        b.plot(pr, meas, "D", ms=V.MS, mfc=V.CIRCUIT, mec="white", mew=V.MEW, zorder=5)
        V.val(NAME, "b: seed %s predicted / estimated energy to onset" % sd, "%.3f / %.3f" % (pr, meas), "data/design_gd/sim_rows.json", "%s")
    b.set_xlim(0.6, 1.1)
    b.set_ylim(0.6, 1.1)
    b.set_xticks([0.6, 0.8, 1.0])
    b.set_yticks([0.6, 0.8, 1.0])
    b.set_xlabel("Predicted energy to onset")
    b.set_ylabel("From simulated onsets")
    hd = [Line2D([], [], ls="", marker="o", ms=V.MS, mfc=V.GRAY, mec="white", mew=V.MEW, label="Default"),
          Line2D([], [], ls="", marker="D", ms=V.MS, mfc=V.CIRCUIT, mec="white", mew=V.MEW, label="Rule, two RKMs")]
    b.legend(handles=hd, loc="upper left", fontsize=V.FS_MIN, handletextpad=0.3, borderaxespad=0.2, labelspacing=0.2)
    paths = {"a": V.save_panel(figa, NAME + "_a"), "b": V.save_panel(figb, NAME + "_b")}
    V.assemble(NAME, W, H, [(paths[k], *CANVAS[k][1]) for k in paths])


if __name__ == "__main__":
    main()
