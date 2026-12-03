"""Supplementary figure si_conduction: the conduction law. Writes figures/out_v7/si_conduction.pdf.
"""
from matplotlib.lines import Line2D

import style_v7_fig34 as S

NAME = "si_conduction"
SRC_LG = "data/new/e4_heat_theory/scan_lg.json"


def main():
    L = S.load_json(S.NEW / "e4_heat_theory" / "scan_lg.json")
    fig, c = S.panel(70.0, 54.0, (13.0, 9.5, 2.5, 3.0))
    seen = set()
    for r in L:
        if abs(r["tau"] - 1) < 1e-9 or (r["law"], r["tau"]) in seen:
            continue
        seen.add((r["law"], r["tau"]))
        dev = 100 * (r["Q0_sim"] / r["Q0_th"] - 1)
        col = S.LOGISTIC if r["law"] == "logistic" else S.PROBIT
        c.plot(r["tau"] * (0.92 if r["law"] == "logistic" else 1.08), dev, "o", ms=S.MS, mfc=col, mec=S.BLACK, mew=S.MEW, zorder=3)
        S.val(NAME, "sampled / theory - 1 (percent), %s tau %s (not printed)" % (r["law"], S.tau_label(r["tau"])), dev, SRC_LG, "%.2f")
    c.axhline(0, color=S.INK, lw=S.LW_GUIDE)
    for y in (-1, 1):
        c.axhline(y, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    c.set_xscale("log")
    c.set_xlim(0.35, 12)
    S.log_axis(c.xaxis, [0.5, 1, 2, 4, 8], ["1/2", "1", "2", "4", "8"])
    c.set_ylim(-1.5, 1.5)
    c.set_yticks([-1, 0, 1])
    c.set_xlabel(S.L_TAU)
    c.set_ylabel("Sampled heat / conduction law $-$ 1 (%)")
    h = [Line2D([], [], ls="", marker="o", ms=S.MS, mfc=S.PROBIT, mec=S.BLACK, mew=S.MEW, label="Probit noise"),
         Line2D([], [], ls="", marker="o", ms=S.MS, mfc=S.LOGISTIC, mec=S.BLACK, mew=S.MEW, label="Logistic noise")]
    c.legend(handles=h, loc="upper left", ncol=2, columnspacing=0.8, fontsize=S.FS_MIN, handletextpad=0.1)
    w = S.save_panel(fig, "si_conduction_a")
    S.dump_numbers(NAME)
    S.assemble(NAME, 70.0, 54.0, [("si_conduction_a", 0, 0)], [])
    return w


if __name__ == "__main__":
    main()
