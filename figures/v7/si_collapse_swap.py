"""Supplementary figure si_collapse_swap: per-layer size collapse and the layer swap. Writes figures/out_v7/si_collapse_swap.pdf.
"""
import math

import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import style_si34 as S

NAME = "si_collapse_swap"
SRC_CURV = "data/v52/general2t_curves.json"
SRCR = S.PAPERS / "data" / "src" / "results"
PW, PH = 90.0, 52.0
BOX = (13.0, 9.5, 3.0, 6.0)


def src(name):
    return S.load_json(SRCR / name / "analysis.json")


def swap_points():
    out = []
    mp = src("e4_fss_mnist28_pair")["ratios"]
    rp = src("e4_fss_realpanel")["ratios"]["fashion"]
    for g, D in (("MNIST", mp), ("Fashion", rp)):
        for arm, m in (("rbm_t", "2t"), ("paper", "circuit"), ("rbm_pcd", "1t")):
            q = D[arm]["ratios"]["chiabs_v"]
            out.append((g, m, q["ratio"], q["log_se"]))
    prl = src("e4_fss_prl")["part2"]["ratios"]
    out.append(("1000", "circuit", prl["paper"]["connected"]["ratio"], prl["paper"]["connected"]["log_se"]))
    out.append(("1000", "1t", prl["rbm_pcd"]["connected"]["ratio"], prl["rbm_pcd"]["connected"]["log_se"]))
    res = src("e4_rkm_reseed")["first_transition"]
    for Nn, key in (("2000", "swap2000"), ("4000", "swap4000")):
        for arm, m in (("rbm_t", "2t"), ("paper", "circuit"), ("rbm_pcd", "1t")):
            r = res[key]["ratios"].get(arm)
            if not r:
                continue
            r = r.get("pooled") or r.get("landed")
            q = r["ratios"]["chiabs_v"]
            out.append((Nn, m, q["ratio"], q["log_se"]))
    return out


def panel_a():
    fig, d = S.panel(PW, PH, BOX)
    groups = ["MNIST", "Fashion", "1000", "2000", "4000"]
    sty = {"2t": (S.INK, "o", -0.22), "circuit": (S.CIRCUIT, "D", 0.0), "1t": (S.GRAY, "o", 0.22)}
    d.axhline(2.0, color=S.BLACK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    d.axhline(1.0, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    for g, m, v, se in swap_points():
        col, mk, dx = sty[m]
        x = groups.index(g) + dx
        d.errorbar([x], [v], yerr=[[v * (1 - math.exp(-se))], [v * (math.exp(se) - 1)]], fmt=mk, ms=S.MS - (0.4 if mk == "D" else 0), mfc=col,
                   mec=S.BLACK if m != "1t" else col, mew=S.MEW, ecolor=col, elinewidth=0.5, capsize=1.0, zorder=4)
        S.val(NAME, "visible swap ratio, %s, %s" % (g, m), v, "data/src/results/(e4_fss_mnist28_pair|e4_fss_realpanel|e4_fss_prl|e4_rkm_reseed)/analysis.json")
    d.axvline(1.5, color=S.GRAY_LIGHT, lw=0.5, zorder=0)
    d.set_xlim(-0.5, 4.5)
    d.set_ylim(0.75, 2.45)
    d.set_xticks(range(5))
    d.set_xticklabels(["MNIST", "Fashion", "1,000", "2,000", "4,000"])
    d.set_yticks([1, 1.5, 2])
    d.text(3.0, 2.44, r"Planted data, $\sqrt{N_vN_h}$", ha="center", va="top", fontsize=S.FS_MIN)
    d.text(4.45, 1.96, r"Shared $N_*$", ha="right", va="top", fontsize=S.FS_MIN)
    d.text(4.45, 0.96, "Single size", ha="right", va="top", fontsize=S.FS_MIN, color=S.GRAY)
    d.set_ylabel("Visible swap ratio")
    h = [Line2D([], [], ls="", marker="o", ms=S.MS, mfc=S.INK, mec=S.BLACK, mew=S.MEW, label="2T RBM"),
         Line2D([], [], ls="", marker="D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, label="RKM"),
         Line2D([], [], ls="", marker="o", ms=S.MS, mfc=S.GRAY, mec=S.GRAY, mew=S.MEW, label="1T RBM")]
    d.legend(handles=h, loc="center left", bbox_to_anchor=(0.0, 0.55), fontsize=S.FS_MIN, handletextpad=0.1, labelspacing=0.2)
    return S.save_panel(fig, "si_cs_a")


nst = lambda r: math.sqrt(S.nstar(r["nv"], r["nh"], r["tau"]))
geo = lambda r: (r["nv"] * r["nh"]) ** 0.25
hm = lambda r: math.sqrt(2.0 / (1.0 / r["nv"] + 1.0 / r["nh"]))


def panel_b(C):
    fig, g = S.panel(PW, PH, BOX)
    sd = {key: float(np.std(np.log([math.sqrt(r["pv"] * r["ph"]) / sz(r) for r in C]))) for key, sz in (("geo", geo), ("nstar", nst), ("harm", hm))}
    for r in C:
        gp = math.sqrt(r["pv"] * r["ph"])
        g.plot(r["tau"] * 0.9, gp / hm(r), "x", ms=S.MS_SMALL, mec=S.GRAY_LIGHT, mew=0.5, zorder=2)
        g.plot(r["tau"] * 1.0, gp / geo(r), "o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.GRAY, mew=0.5, zorder=3)
        g.plot(r["tau"] * 1.11, gp / nst(r), "o", ms=S.MS_SMALL + 0.5, mfc=S.tau_color(r["tau"]), mec=S.BLACK, mew=S.RUN_MEW if r["ex"] else S.MEW, zorder=4)
    g.set_xscale("log")
    g.set_xlim(0.2, 20)
    g.set_ylim(0.13, 0.47)
    S.log_axis(g.xaxis, [0.25, 0.5, 1, 2, 4, 8, 16], ["1/4", "1/2", "1", "2", "4", "8", "16"])
    g.set_xlabel(S.L_TAU)
    g.set_ylabel(r"Peak $\sqrt{\chi_v\chi_h}$ / size")
    v = {k: S.val(NAME, "rms log scatter, %s" % k, sd[k], SRC_CURV + " (std of log peak/size, 51 machines)") for k in ("nstar", "geo", "harm")}
    h = [Line2D([], [], ls="", marker="o", ms=S.MS_SMALL + 0.5, mfc=S.tau_color(2.0), mec=S.BLACK, mew=S.MEW, label=r"Shared size $\sqrt{N_*}$, rms %s" % v["nstar"]),
         Line2D([], [], ls="", marker="o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.GRAY, mew=0.5, label=r"Single size $(N_vN_h)^{1/4}$, rms %s" % v["geo"]),
         Line2D([], [], ls="", marker="x", ms=S.MS_SMALL, mec=S.GRAY_LIGHT, mew=0.5, label="Harmonic mean, rms %s" % v["harm"])]
    lg = g.legend(handles=h, loc="upper left", fontsize=S.FS_MIN, handletextpad=0.1, labelspacing=0.2,
                  title="%s machines, rms log scatter of the peaks" % S.val(NAME, "machines in b to d", len(C), SRC_CURV, "%d"), title_fontsize=S.FS_MIN)
    lg._legend_box.align = "left"
    return S.save_panel(fig, "si_cs_b")


def panel_cd(C, sz, lab, name, legend):
    fig, ax = S.panel(PW, PH, BOX)
    for r in sorted(C, key=lambda r: (r["ex"], abs(math.log(r["tau"])))):
        o = np.argsort(r["w"])
        y = np.sqrt(r["cv"] * r["ch"])[o] / sz(r)
        ax.plot(r["w"][o], y, color=S.BLACK if r["ex"] else S.tau_color(r["tau"]), lw=1.0 if r["ex"] else 0.45, alpha=1 if r["ex"] else 0.55,
                zorder=5 if r["ex"] else 2)
    ax.set_xlim(0.75, 1.7)
    ax.set_ylim(0, 0.45)
    ax.set_xlabel(S.L_WEFF)
    ax.set_ylabel(r"$\sqrt{\chi_v\chi_h}$ / size")
    ax.set_title(lab, fontsize=S.FS_LABEL, pad=2)
    if legend:
        ax.plot([], [], color=S.BLACK, lw=1.0, label="196 visible, 784 hidden")
        ax.legend(loc="upper right", fontsize=S.FS_MIN, handlelength=1.3)
    else:
        cax = S.add_mm(fig, PW, PH, 16.0, 31.0, 1.5, 11.0)
        lo, hi = S.TAU_LOG2
        cb = fig.colorbar(ScalarMappable(norm=colors.Normalize(lo, hi), cmap=S.TAU_CMAP), cax=cax)
        cb.set_ticks([-4, -2, 0, 2, 4])
        cb.set_ticklabels(["1/16", "1/4", "1", "4", "16"])
        cb.ax.tick_params(labelsize=S.FS_TICK, length=1.5, pad=1)
        cb.outline.set_linewidth(0.4)
        cax.set_title(r"$\tau$", fontsize=S.FS_LABEL, pad=2)
    return S.save_panel(fig, name)


def main():
    C = S.general2t_curves()
    w = panel_a() + panel_b(C)
    w += panel_cd(C, geo, r"Single size $(N_vN_h)^{1/4}$", "si_cs_c", False)
    w += panel_cd(C, nst, r"Shared size $\sqrt{N_*}$", "si_cs_d", True)
    S.dump_numbers(NAME)
    S.assemble(NAME, S.PAGE_W, 2 * PH, [("si_cs_a", 0, 0), ("si_cs_b", 90, 0), ("si_cs_c", 0, PH), ("si_cs_d", 90, PH)],
               [("a", 0.5, 0.5), ("b", 90.5, 0.5), ("c", 0.5, PH + 0.5), ("d", 90.5, PH + 0.5)])
    return w


if __name__ == "__main__":
    main()
