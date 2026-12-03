"""Main Fig. 6 (file fig7_design.pdf, e4-fig34, redesign of 2026-12-03): setting the noise by the theory speeds up training of the RKM.
180 x 55 mm, three panels (62, 62, 56 mm). Style: style_final through style_si34.

  a  the optimization, on one RKM (196 visible x 784 hidden, 14 x 14 MNIST, the machine of b): updates needed to learn the first pattern,
     relative to the default noise, predicted from the untrained couplings (dr_theory.onset_ratio with each seed's own s0; line, seed mean;
     band, seed range) against the factor c by which the comparator noise is reduced. Shaded: c above 1/w_edge^2, where the untrained machine
     would order on noise alone ('too little noise'). The rule c* = (0.95/w_edge)^2 sits just below it. Points: measured, default and rule
     (mean over 3 seeds; bar, seed range).
  b  training sped up: the strength of the learned pattern (largest effective coupling) against training updates, 3 seeds at each setting;
     dashed, the level that counts as learned (1.10, three tracker points in a row).
  c  across data sets: times faster (onset update without the rule over with it) per data family for the RKM test machines (bars, mean;
     whiskers, range), with the predicted value (diamond); dashed, no speed-up.
Data: papers/data/new/e4_fig6_runs/f1_runs.json (new runs, a and b); papers/data/new/e4_design_rule/{ed_design_rule,scored_gen}.json (c).
"""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import style_si34 as S

NAME = "fig7_design"
SRC_F1 = "papers/data/new/e4_fig6_runs/f1_runs.json"
SRCD = "papers/data/new/e4_design_rule/ed_design_rule.json"
H = 55.0
WA, WB, WC = 62.0, 62.0, 56.0
WCRIT, GAMMA = 1.0, 0.30                 # dr_theory.py (Supplementary Note 6)
FAMS = [("mnist", "MNIST"), ("fashion", "Fashion"), ("kmnist", "KMNIST"), ("cifar", "CIFAR"), ("text", "Text"), ("planted", "Planted")]
GREEN_DARK = "#3f6e3d"
DEF_COL = "#8a8f96"


def ratio(c, s0):
    return (WCRIT / np.sqrt(c) - s0) * c ** (-GAMMA) / (WCRIT - s0)


def panel_a(F):
    fig, a = S.panel(WA, H, (11.0, 9.5, 2.5, 3.0))
    th = list(F["theory"]["seeds"].values())
    s0 = np.array([t["s0"] for t in th]); cs = np.array([t["c_star"] for t in th]); cc = np.array([t["c_crit"] for t in th])
    c = np.linspace(1.0, 2.7, 300)
    R = np.array([ratio(c, s) for s in s0])
    ins = c <= cc.mean()
    a.axvspan(cc.mean(), 2.7, color=S.GRAY_LIGHT, alpha=0.55, lw=0, zorder=0)
    a.fill_between(c[ins], R.min(0)[ins], R.max(0)[ins], color=S.CIRCUIT, alpha=0.25, lw=0, zorder=1)
    a.plot(c[ins], ratio(c[ins], s0.mean()), color=GREEN_DARK, lw=S.LW, zorder=2)
    a.text(0.985, 0.97, "Too\nlittle\nnoise", transform=a.transAxes, ha="right", va="top", fontsize=S.FS_NOTE, color=S.INK, linespacing=1.0)
    runs = F["runs"]
    d = {s: np.array([r["onset_first"] for r in sorted(runs, key=lambda r: r["seed"]) if r["setting"] == s], float) for s in ("default", "rule")}
    pr = d["rule"] / d["default"]
    mx = d["default"].mean()
    for x, y, lo, hi, col in ((1.0, 1.0, d["default"].min() / mx, d["default"].max() / mx, DEF_COL),
                              (cs.mean(), pr.mean(), pr.min(), pr.max(), S.CIRCUIT)):
        a.errorbar([x], [y], yerr=[[y - lo], [hi - y]], fmt="o", ms=S.MS + 0.6, mfc=col, mec=S.BLACK, mew=S.MEW, ecolor=S.INK, elinewidth=0.5,
                   capsize=1.2, zorder=6, clip_on=False)
    a.annotate("Default", xy=(1.0, 1.0), xytext=(1.12, 1.03), fontsize=S.FS_NOTE, va="center", ha="left", color=S.INK)
    a.annotate("Rule $c^*$", xy=(cs.mean(), pr.mean()), xytext=(cs.mean() - 0.07, 0.62), fontsize=S.FS_NOTE, ha="right", va="center", color=GREEN_DARK,
               arrowprops=dict(arrowstyle="-", lw=0.4, color=GREEN_DARK, shrinkA=0.5, shrinkB=2.0))
    a.axvline(cs.mean(), color=GREEN_DARK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    a.set_xlim(0.9, 2.7)
    a.set_ylim(0, 1.15)
    a.set_xticks([1, 1.5, 2, 2.5])
    a.set_xlabel(r"Noise reduced by factor $c$")
    a.set_ylabel("Updates to learn (default = 1)")
    h = [Line2D([], [], color=GREEN_DARK, lw=S.LW, label="Predicted"),
         Line2D([], [], ls="", marker="o", ms=S.MS + 0.6, mfc="white", mec=S.BLACK, mew=S.MEW, label="Measured")]
    a.legend(handles=h, loc="lower left", fontsize=S.FS_LEGEND, handlelength=1.2, borderaxespad=0.3)
    S.val(NAME, "a: c* mean over 3 seeds (plotted)", float(cs.mean()), SRC_F1 + " (theory.seeds.c_star)", "%.3f")
    S.val(NAME, "a: c* range (not printed)", "%.3f to %.3f" % (cs.min(), cs.max()), SRC_F1 + " (theory.seeds.c_star)", "%s")
    S.val(NAME, "a: too-little-noise edge 1/w_edge^2, mean (plotted)", float(cc.mean()), SRC_F1 + " (theory.seeds.c_crit)", "%.3f")
    S.val(NAME, "a: s0 range (band)", "%.3f to %.3f" % (s0.min(), s0.max()), SRC_F1 + " (theory.seeds.s0)", "%s")
    S.val(NAME, "a: predicted ratio at each seed's c*, mean (not printed)", float(np.mean([t["onset_ratio_pred"] for t in th])), SRC_F1 + " (theory.seeds.onset_ratio_pred)", "%.3f")
    S.val(NAME, "a: measured onset ratio, rule over default, paired by seed, mean (plotted)", float(pr.mean()), SRC_F1 + " (runs.onset_first)", "%.3f")
    S.val(NAME, "a: measured onset ratio range (plotted)", "%.3f to %.3f" % (pr.min(), pr.max()), SRC_F1 + " (runs.onset_first)", "%s")
    S.val(NAME, "a: default onset updates, seeds 300 to 302 (not printed)", ", ".join("%d" % v for v in d["default"]), SRC_F1 + " (runs.onset_first)", "%s")
    S.val(NAME, "a: rule onset updates, seeds 300 to 302 (not printed)", ", ".join("%d" % v for v in d["rule"]), SRC_F1 + " (runs.onset_first)", "%s")
    return S.save_panel(fig, NAME + "_a")


def panel_b(F):
    fig, b = S.panel(WB, H, (11.0, 9.5, 2.5, 3.0))
    on = {"default": [], "rule": []}
    for r in F["runs"]:
        col, lw = (DEF_COL, S.LW) if r["setting"] == "default" else (S.CIRCUIT, S.LW)
        b.plot(r["steps"], r["top_weff"], color=col, lw=lw, alpha=0.9, zorder=3 if r["setting"] == "rule" else 2)
        on[r["setting"]].append(r["onset_first"])
    b.axhline(1.10, color=S.INK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    b.text(990, 1.13, "pattern learned", ha="right", va="bottom", fontsize=S.FS_NOTE, color=S.INK)
    md, mr = float(np.mean(on["default"])), float(np.mean(on["rule"]))
    b.annotate("", xy=(mr, 0.42), xytext=(md, 0.42), arrowprops=dict(arrowstyle="-|>", lw=0.6, color=S.INK, mutation_scale=5, shrinkA=0, shrinkB=0))
    for x in (md, mr):
        b.plot([x, x], [0.38, 0.46], color=S.INK, lw=0.5)
    k = S.val(NAME, "b: times faster, mean default onset / mean rule onset (printed)", md / mr, SRC_F1 + " (runs.onset_first)", "%.1f")
    b.text((md + mr) / 2, 0.47, "%s times sooner" % k, ha="center", va="bottom", fontsize=S.FS_NOTE)
    S.val(NAME, "b: mean onset, default (arrow tail)", md, SRC_F1 + " (runs.onset_first)", "%.0f")
    S.val(NAME, "b: mean onset, rule (arrow head)", mr, SRC_F1 + " (runs.onset_first)", "%.0f")
    for s in ("default", "rule"):
        ll = [r["ll_heldout_final"] for r in F["runs"] if r["setting"] == s]
        S.val(NAME, "b: held-out reconstruction log-likelihood per spin at 1000 updates, %s, mean (not printed)" % s, float(np.mean(ll)), SRC_F1 + " (runs.ll_heldout_final)", "%.4f")
    b.set_xlim(0, 1000)
    b.set_ylim(0.3, 1.8)
    b.set_xticks([0, 250, 500, 750, 1000])
    b.set_xticklabels(["0", "250", "500", "750", "1,000"])
    b.set_xlabel("Training update")
    b.set_ylabel("Strength of the learned pattern")
    h = [Line2D([], [], color=S.CIRCUIT, lw=S.LW, label="Noise set by the rule"), Line2D([], [], color=DEF_COL, lw=S.LW, label="Default noise")]
    b.legend(handles=h, loc="lower right", fontsize=S.FS_LEGEND, handlelength=1.2, borderaxespad=0.3)
    return S.save_panel(fig, NAME + "_b")


def panel_c(D):
    fig, c = S.panel(WC, H, (9.0, 9.5, 2.5, 3.0))
    x = np.arange(len(FAMS))
    for i, (fam, lab) in enumerate(FAMS):
        rows = [o for o in D["onset"] if o["fam"] == fam and o["kind"] == "circuit"]
        f = np.array([1.0 / o["ratio"] for o in rows]); p = float(np.mean([1.0 / o["clock"] for o in rows]))
        c.bar(i, f.mean(), 0.64, color=S.CIRCUIT, edgecolor=GREEN_DARK, lw=0.5, zorder=2)
        c.errorbar([i], [f.mean()], yerr=[[f.mean() - f.min()], [f.max() - f.mean()]], fmt="none", ecolor=S.INK, elinewidth=0.5, capsize=1.0, zorder=3)
        c.plot(i, p, "D", ms=S.MS, mfc="white", mec=S.INK, mew=0.6, zorder=4)
        S.val(NAME, "c: times faster, %s, mean over %d RKMs (bar)" % (lab, len(rows)), float(f.mean()), SRCD + " (onset, kind circuit, 1/ratio)", "%.2f")
        S.val(NAME, "c: times faster predicted, %s (diamond)" % lab, p, SRCD + " (onset, kind circuit, 1/clock)", "%.2f")
    allf = [1.0 / o["ratio"] for o in D["onset"] if o["kind"] == "circuit"]
    S.val(NAME, "c: times faster, all %d RKM test machines, mean (not printed)" % len(allf), float(np.mean(allf)), SRCD, "%.2f")
    ll = D["circuit_ll"]
    S.val(NAME, "c (text only): RKMs with higher held-out likelihood at 3000 updates", "%d of %d" % (sum(m["d3000"] > 0 for m in ll), len(ll)), SRCD + " (circuit_ll.d3000)", "%s")
    S.val(NAME, "c (text only): mean held-out likelihood gain per spin at 3000 updates", float(np.mean([m["d3000"] for m in ll])), SRCD + " (circuit_ll.d3000)", "%.3f")
    c.axhline(1.0, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    c.set_xticks(x)
    c.set_xticklabels([f[1] for f in FAMS], rotation=35, ha="right", rotation_mode="anchor")
    c.set_xlim(-0.6, len(FAMS) - 0.4)
    c.set_ylim(0, 3.6)
    c.set_yticks([0, 1, 2, 3])
    c.set_ylabel("Times faster")
    h = [Patch(facecolor=S.CIRCUIT, edgecolor=GREEN_DARK, lw=0.5, label="Measured"),
         Line2D([], [], ls="", marker="D", ms=S.MS, mfc="white", mec=S.INK, mew=0.6, label="Predicted")]
    c.legend(handles=h, loc="upper left", ncol=2, fontsize=S.FS_LEGEND, handlelength=1.0, columnspacing=0.8, handletextpad=0.3, borderaxespad=0.3)
    return S.save_panel(fig, NAME + "_c")


def main():
    F = S.load_json(S.NEW / "e4_fig6_runs" / "f1_runs.json")
    D = S.load_json(S.NEW / "e4_design_rule" / "ed_design_rule.json")
    w = panel_a(F) + panel_b(F) + panel_c(D)
    S.dump_numbers(NAME)
    S.assemble(NAME, S.W_DOUBLE, H, [(NAME + "_a", 0, 0), (NAME + "_b", WA, 0), (NAME + "_c", WA + WB, 0)],
               [("a", 0.5, 0.5), ("b", WA + 0.5, 0.5), ("c", WA + WB + 0.5, 0.5)])
    return w


if __name__ == "__main__":
    main()
