"""Supplementary figure si_design_rule: the loop-gain design rule tested on held-out machines. Writes figures/out_v7/si_design_rule.pdf.
"""
from collections import defaultdict

import numpy as np
from matplotlib.lines import Line2D

import style_final_panels as V

NAME = "si_design_rule"
SRC = "data/new/e4_design_rule/ed_design_rule.json"
SRCS = "data/new/e4_design_rule/scored_gen.json"
W, H = 180.0, 54.0
CANVAS = {"a": ((64, 54), (0, 0)), "b": ((64, 54), (64, 0)), "c": ((52, 54), (128, 0))}
PLOT = dict(left=12.0, bottom=9.5, right=2.0, top=5.5)
FAMS = [("mnist", "MNIST"), ("fashion", "Fashion"), ("kmnist", "KMNIST"), ("cifar", "CIFAR"), ("text", "Text"), ("planted", "Planted")]
KINDS = [("circuit", "RKM", V.CIRCUIT, "D", -0.25), ("probit", "Probit RBM", V.PROBIT, "o", 0.0), ("logistic", "Logistic RBM", V.LOGISTIC, "o", 0.25)]


def main():
    D = V.load_json(V.NEW / "e4_design_rule" / "ed_design_rule.json")
    SC = V.load_json(V.NEW / "e4_design_rule" / "scored_gen.json")["clauses"]
    rng = np.random.default_rng(3)          # the jitter of the v6 figure, drawn in the same order
    figa, a = V.panel(*CANVAS["a"][0], letter="a", **PLOT)
    figb, b = V.panel(*CANVAS["b"][0], letter="b", **PLOT)
    figc, c = V.panel(*CANVAS["c"][0], letter="c", **PLOT)

    clock = defaultdict(list)
    for i, (fam, _) in enumerate(FAMS):
        for kind, _, col, mk, dx in KINDS:
            for o in [o for o in D["onset"] if o["fam"] == fam and o["kind"] == kind]:
                a.plot(i + dx + rng.uniform(-0.07, 0.07), o["ratio"], mk, ms=V.MS_SMALL + (0.3 if kind == "circuit" else 0), mfc=col, mec="white",
                       mew=0.25, alpha=0.85, zorder=3)
                clock[fam].append(o["clock"])
        cl = float(np.mean(clock[fam]))
        a.plot([i - 0.42, i + 0.42], [cl, cl], color=V.BLACK, lw=V.LW, zorder=4)
        V.val(NAME, "clock prediction, mean over cells, %s; plotted, not printed" % fam, cl, SRC + " (onset, clock)", "%.3f")
    a.set_xticks(range(len(FAMS)))
    a.set_xticklabels([f[1] for f in FAMS], fontsize=V.FS_TICK)
    a.set_xlim(-0.6, len(FAMS) - 0.4)
    a.set_ylim(0.30, 0.50)
    a.set_yticks([0.3, 0.35, 0.4, 0.45, 0.5])
    a.set_ylabel("Onset with rule / default")
    g1, g2 = SC["G1"]["extra"], SC["G2"]["extra"]
    V.text(a, 0.02, 0.97, "Mean: RKM %s, RBM %s" % (V.val(NAME, "circuit onset ratio, mean over pairs", g2["ratio_mean"], SRCS + " (G2 ratio_mean)", "%.3f"),
                                                       V.val(NAME, "RBM onset ratio, mean over pairs", g1["ratio_mean"], SRCS + " (G1 ratio_mean)", "%.3f")),
           ha="left", va="top", transform=a.transAxes, size=V.FS_MIN)
    hd = [Line2D([], [], ls="", marker=mk, ms=V.MS_SMALL + 0.4, mfc=col, mec="white", mew=0.25, label=lab) for _, lab, col, mk, _ in KINDS]
    hd.append(Line2D([], [], color=V.BLACK, lw=V.LW, label="Clock"))
    a.legend(handles=hd, loc="lower left", ncol=2, fontsize=V.FS_MIN, handletextpad=0.3, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15, columnspacing=0.5)

    for i, (fam, _) in enumerate(FAMS):
        rows = [m for m in D["circuit_ll"] if m["fam"] == fam]
        for m in rows:
            j = rng.uniform(-0.06, 0.06)
            b.plot(i - 0.14 + j, m["d3000"], "D", ms=V.MS_SMALL + 0.3, mfc=V.CIRCUIT, mec="white", mew=0.25, zorder=3)
            b.plot(i + 0.14 + j, m["d10000"], "D", ms=V.MS_SMALL + 0.3, mfc="white", mec=V.CIRCUIT, mew=0.5, zorder=3)
        mu = float(np.mean([m["d3000"] for m in rows]))
        b.plot([i - 0.32, i + 0.04], [mu, mu], color=V.BLACK, lw=V.LW, zorder=4)
        V.val(NAME, "circuit gain at 3000 updates, mean, %s (n %d); plotted, not printed" % (fam, len(rows)), mu, SRC + " (circuit_ll, d3000)", "%.3f")
    b.axhline(0, color=V.BLACK, lw=V.LW_GUIDE)
    b.set_xticks(range(len(FAMS)))
    b.set_xticklabels([f[1] for f in FAMS], fontsize=V.FS_TICK)
    b.set_xlim(-0.6, len(FAMS) - 0.4)
    b.set_ylim(-0.01, 0.12)
    b.set_ylabel("RKM log-likelihood gain per spin")
    nm = len(D["circuit_ll"])
    npos = sum(1 for m in D["circuit_ll"] if m["d3000"] > 0)
    V.text(b, 0.02, 0.97, "Positive on %s of %s machines" % (V.val(NAME, "circuit machines with a positive gain at 3000", npos, SRC, "%d"),
                                                             V.val(NAME, "circuit machines", nm, SRC, "%d")),
           ha="left", va="top", transform=b.transAxes, size=V.FS_MIN)
    hd = [Line2D([], [], ls="", marker="D", ms=V.MS_SMALL + 0.4, mfc=V.CIRCUIT, mec="white", mew=0.25, label="3,000 updates"),
          Line2D([], [], ls="", marker="D", ms=V.MS_SMALL + 0.4, mfc="white", mec=V.CIRCUIT, mew=0.5, label="10,000 updates"),
          Line2D([], [], color=V.BLACK, lw=V.LW, label="Mean, 3,000")]
    b.legend(handles=hd, loc="upper right", bbox_to_anchor=(1.0, 0.9), fontsize=V.FS_MIN, handletextpad=0.3, handlelength=1.2, borderaxespad=0.1, labelspacing=0.15)

    styles = {"mnist": (V.INK, "-", "o"), "kmnist": (V.INK, V.DASH, "s"), "fashion": (V.GRAY, "-", "o"), "cifar": (V.GRAY, V.DOT, "v"),
              "text": (V.GRAY, V.DASH, "^"), "planted": (V.GRAY_LIGHT, "-", "D")}
    xoff = {"mnist": 0.97, "fashion": 1.03, "kmnist": 0.94, "cifar": 1.06, "text": 1.0, "planted": 1.09}
    for fam, lab in FAMS:
        col, ls, mk = styles[fam]
        cells = [x for x in D["rbm_ll3000"] if x["fam"] == fam]
        taus = sorted({x["tau"] for x in cells})
        for x in cells:
            c.plot(x["tau"] * xoff[fam] * (1 + rng.uniform(-0.02, 0.02)), x["d"], mk, ms=1.4, mfc=col, mec="none", alpha=0.35, zorder=2)
        mu = [float(np.mean([x["d"] for x in cells if x["tau"] == t])) for t in taus]
        c.plot([t * xoff[fam] for t in taus], mu, ls=ls, color=col, lw=V.LW, marker=mk, ms=V.MS_SMALL + 0.4, mfc=col, mec="white", mew=0.25, zorder=4)
        for t, m in zip(taus, mu):
            V.val(NAME, "RBM gain at 3000, %s tau %s, mean of %d cells; plotted, not printed" % (fam, V.tau_label(t), sum(1 for x in cells if x["tau"] == t)), m,
                  SRC + " (rbm_ll3000)", "%.3f")
    c.axhline(0, color=V.BLACK, lw=V.LW_GUIDE)
    c.axvspan(0.35, 0.75, color=V.BAND, lw=0, zorder=0)
    c.set_xscale("log")
    c.set_xlim(0.35, 5.5)
    V.log_axis(c.xaxis, [0.5, 1, 2, 4])
    c.set_ylim(-0.13, 0.25)
    c.set_yticks([-0.1, 0, 0.1, 0.2])
    c.set_xlabel(V.L_TAU)
    c.set_ylabel("RBM log-likelihood gain per spin")
    V.text(c, 0.04, 0.03, "Hidden\nhotter", ha="left", va="bottom", transform=c.transAxes, size=V.FS_MIN, color=V.GRAY)
    hd = [Line2D([], [], ls=styles[f][1], color=styles[f][0], lw=V.LW, marker=styles[f][2], ms=V.MS_SMALL + 0.4, mfc=styles[f][0], mec="white", mew=0.25,
                 label=lab) for f, lab in FAMS]
    c.legend(handles=hd, loc="upper left", ncol=2, fontsize=V.FS_MIN, handlelength=2.0, handletextpad=0.3, borderaxespad=0.1, labelspacing=0.15,
             columnspacing=0.6)
    paths = {"a": V.save_panel(figa, NAME + "_a"), "b": V.save_panel(figb, NAME + "_b"), "c": V.save_panel(figc, NAME + "_c")}
    V.assemble(NAME, W, H, [(paths[k], *CANVAS[k][1]) for k in paths])


if __name__ == "__main__":
    main()
