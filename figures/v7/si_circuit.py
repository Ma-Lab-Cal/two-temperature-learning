"""Supplementary figure si_circuit: the circuit's fluctuation ratio, temperatures, heat and sizes. Writes figures/out_v7/si_circuit.pdf.
"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

import style_final_panels as V

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
from fig6_circuit import curve, ratio_points  # noqa: E402

NAME = "si_circuit"
P3 = V.NEW / "e4_rkm_part3"
SRC = "data/new/e4_rkm_part3/"
W, H = 180.0, 98.0
CANVAS = {"a": ((45, 49), (0, 0)), "b": ((45, 49), (45, 0)), "c": ((45, 49), (90, 0)), "d": ((45, 49), (135, 0)),
          "e": ((45, 49), (0, 49)), "f": ((135, 49), (45, 49))}
PLOT = dict(left=11.5, bottom=9.5, right=1.5, top=5.5)


def new(k, **kw):
    (w, h), _ = CANVAS[k]
    return V.panel(w, h, letter=k, **dict(PLOT, **kw))


def panel_a(RE, OWN):
    fig, c = new("a")
    xs = np.array([0.38, 5.5])
    c.plot(xs, xs, color=V.BLACK, lw=V.LW_GUIDE, zorder=1, ls=V.DASH)
    for tau, ratio, mach, prot in ratio_points(RE, OWN):
        col = V.CIRCUIT if mach == "circuit" else V.MODEL
        mk = "D" if mach == "circuit" else "o"
        c.plot(tau * (1.0 if mach == "circuit" else 1.1), ratio, mk, ms=V.MS - (0.4 if mk == "D" else 0.2), mfc=col if prot == "dense" else "white", mec=col,
               mew=0.6, zorder=4 if mach == "circuit" else 3)
    c.set_xscale("log")
    c.set_yscale("log")
    V.log_axis(c.xaxis, [0.5, 1, 2, 4])
    V.log_axis(c.yaxis, [0.5, 1, 2, 4])
    c.set_xlim(0.38, 5.5)
    c.set_ylim(0.38, 5.5)
    c.set_xlabel(r"$\tau=\sqrt{r}$")
    c.set_ylabel(V.L_RATIO + " at the peak")
    hd = [Line2D([], [], ls="", marker="D", ms=V.MS - 0.4, mfc=V.CIRCUIT, mec=V.CIRCUIT, label="RKM"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.2, mfc=V.MODEL, mec=V.MODEL, label="2T RBM"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.2, mfc="white", mec=V.GRAY, mew=0.6, label="Grid protocol")]
    c.legend(handles=hd, loc="upper left", fontsize=V.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    for key, tau in (("m14_h196", 1), ("m14_h784", 2), ("m7_h784", 4)):   # the three values quoted in the main text
        V.val(NAME, "chi_h/chi_v, circuit, %s (tau %d, grid protocol)" % (key, tau), RE[f"{key}|paper"]["agg"]["chi_h_over_chi_v"]["mean"],
              SRC + "running_example.json (%s|paper, chi_h_over_chi_v.mean); plotted, not printed" % key, "%.3f")
    return V.save_panel(fig, NAME + "_a")


def panel_b(FDR):
    fig, a = new("b")
    lam = np.linspace(0.3, 0.95, 50)
    for q in (0.5, 2.0):
        a.plot(lam, (1 + lam / q) / (1 + lam), color=V.COLD if q == 0.5 else V.HOT, lw=V.LW_THIN + 0.2)
        a.plot(lam, (1 + lam * q) / (1 + lam), color=V.HOT if q == 0.5 else V.COLD, lw=V.LW_THIN + 0.2, ls=V.DASH)
    bins = np.arange(0.3, 0.95, 0.06)
    for arm, mk in (("paper", "o"), ("rbm_t", "D")):
        rows_by = {"cold": [], "hot": []}
        for key, rows in FDR["rows"].items():
            nv, nh = map(int, key.split("_")[:2])
            if key.split("_", 2)[2] != arm or nv == nh:
                continue
            q = (nv / nh) ** 0.5
            for r in rows:
                cold, hot = (r["Th"], r["Tv"]) if q < 1 else (r["Tv"], r["Th"])
                rows_by["cold"].append((r["w"] ** 2, cold))
                rows_by["hot"].append((r["w"] ** 2, hot))
        for which, col in (("cold", V.COLD), ("hot", V.HOT)):
            arr = np.array(rows_by[which])
            idx = np.digitize(arr[:, 0], bins)
            xm, ym, ye = [], [], []
            for b_ in np.unique(idx):
                sel = arr[idx == b_]
                if len(sel) >= 4:
                    xm.append(sel[:, 0].mean()); ym.append(sel[:, 1].mean()); ye.append(sel[:, 1].std(ddof=1) / math.sqrt(len(sel)))
            a.errorbar(np.array(xm) + (0.006 if arm == "rbm_t" else 0), ym, yerr=ye, fmt=mk, ms=V.MS_SMALL + 0.3, color=col, mfc=col if arm == "paper" else "white",
                       mec=col, mew=0.6, elinewidth=0.5, capsize=0.8, zorder=4)
    a.axhline(1, color=V.GRAY, lw=V.LW_GUIDE, ls=V.DOT)
    a.set_xlim(0.3, 0.95)
    a.set_ylim(0.6, 1.75)
    a.set_xticks([0.4, 0.6, 0.8])
    a.set_xlabel(r"Loop gain $\lambda=w_{\rm eff}^2$")
    a.set_ylabel(r"$T_{\rm FDR}/T_{\rm bath}$")
    V.text(a, 0.32, 1.70, r"$(T+\lambda T')/(1+\lambda)$", ha="left", va="center", size=V.FS_MIN)
    V.text(a, 0.94, 1.57, "Colder layer", color=V.COLD, ha="right", size=V.FS_MIN)
    V.text(a, 0.94, 0.66, "Hotter layer", color=V.HOT, ha="right", size=V.FS_MIN)
    hd = [Line2D([], [], ls="", marker="o", ms=V.MS_SMALL + 0.3, mfc=V.GRAY, mec=V.GRAY, label="RKM"),
          Line2D([], [], ls="", marker="D", ms=V.MS_SMALL + 0.3, mfc="white", mec=V.GRAY, mew=0.6, label="2T RBM")]
    a.legend(handles=hd, loc="center left", bbox_to_anchor=(0.0, 0.74), fontsize=V.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    return V.save_panel(fig, NAME + "_b")


def panel_c(CUR, RE):
    fig, b = new("c")
    for arm, col, ls in (("paper", V.CIRCUIT, "-"), ("rbm_y1", V.MODEL, V.DASH)):
        for s in (0, 1, 2):
            c, nv, nh = curve(CUR, arm, s)
            ok = np.isfinite(c["sig_sigma_lin_cv"]) & np.isfinite(c["e_tot"])
            st, lin, e = c["step"][ok], c["sig_sigma_lin_cv"][ok], c["e_tot"][ok]
            q0 = lin[:5].mean()
            m = st <= 3000
            b.plot(e[m], lin[m] / q0, color=col, ls=ls, lw=V.LW_THIN + 0.2)
    k = RE["m14_h784|paper"]["agg"]["k_e"]["mean"]
    x = np.linspace(0, 0.45, 10)
    b.plot(x, 1 - k * x, color=V.BLACK, lw=V.LW_GUIDE, ls=V.DOT)
    V.text(b, 0.30, 0.66, r"$1-%s\,e$" % V.val(NAME, "heat-law coefficient k_e, circuit", k, SRC + "running_example.json (m14_h784|paper, k_e.mean)"),
           ha="left", size=V.FS_MIN)
    b.set_xlim(0, 0.72)
    b.set_ylim(0, 1.1)
    b.set_xlabel(V.L_E)
    b.set_ylabel(V.L_Q)
    hd = [Line2D([], [], color=V.CIRCUIT, lw=V.LW, label="RKM"), Line2D([], [], color=V.MODEL, lw=V.LW_THIN + 0.2, ls=V.DASH, label="2T RBM")]
    b.legend(handles=hd, loc="upper right", fontsize=V.FS_MIN, handlelength=1.4, borderaxespad=0.1)
    return V.save_panel(fig, NAME + "_c")


def panel_d(RE):
    fig, c = new("d")
    for key, r, ds in (("m7_h49", 1, "7"), ("m7_h196", 4, "7"), ("m7_h784", 16, "7"), ("m14_h196", 1, "14"), ("m14_h784", 4, "14")):
        mk = "o" if ds == "14" else "s"
        c.plot(r, RE[f"{key}|paper"]["agg"]["sigma0_per_spin"]["mean"], mk, ms=V.MS, mfc=V.CIRCUIT, mec=V.BLACK, mew=V.MEW)
        c.plot(r * 1.13, RE[f"{key}|rbm_y1"]["agg"]["sigma0_per_spin"]["mean"], mk, ms=V.MS - 0.2, mfc="white", mec=V.MODEL, mew=0.6)
    for key in ("m14_h784|rbm_1t", "m7_h196|rbm_1t"):
        c.plot(4 * 0.87, RE[key]["agg"]["sigma0_per_spin"]["mean"], "o", mfc=V.GRAY, mec=V.GRAY, ms=V.MS - 0.4)
    V.val(NAME, "heat at init per spin and sweep, circuit, r = 4 (14 x 14); plotted, not printed", RE["m14_h784|paper"]["agg"]["sigma0_per_spin"]["mean"],
          SRC + "running_example.json (m14_h784|paper, sigma0_per_spin.mean)", "%.4f")
    c.set_xscale("log")
    c.set_yscale("log")
    V.log_axis(c.xaxis, [1, 4, 16])
    c.set_xlim(0.7, 24)
    c.set_ylim(8e-6, 3)
    V.pow10(c.yaxis)
    c.set_xlabel(V.L_R)
    c.set_ylabel(r"$\sigma_0$ (nats per spin and sweep)")
    hd = [Line2D([], [], ls="", marker="o", ms=V.MS, mfc=V.CIRCUIT, mec=V.BLACK, mew=V.MEW, label="RKM"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.2, mfc="white", mec=V.MODEL, mew=0.6, label=r"2T RBM, same $\tau$"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.4, mfc=V.GRAY, mec=V.GRAY, label="One temperature"),
          Line2D([], [], ls="", marker="s", ms=V.MS, mfc=V.GRAY_LIGHT, mec=V.GRAY, mew=0.5, label=r"$7\times7$ (circles $14\times14$)")]
    c.legend(handles=hd, loc="upper left", fontsize=V.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    return V.save_panel(fig, NAME + "_d")


def panel_e(OWN):
    fig, d = new("e")
    xs = np.logspace(math.log10(30), math.log10(5000), 20)
    cc = OWN["fit_dense_rkm"]["c_half"]
    d.plot(xs, cc * np.sqrt(xs), color=V.BLACK, lw=V.LW_GUIDE, ls=V.DASH, zorder=1)
    for v in OWN["machines"].values():
        if v["machine"] != "rkm":
            continue
        filled = v["protocol"] == "dense"
        d.plot(v["n_v"], v["chi_v"], "s", ms=V.MS, mfc=V.CIRCUIT if filled else "white", mec=V.CIRCUIT if not filled else V.BLACK, mew=0.6, zorder=4)
        d.plot(v["n_h"], v["chi_h"], "h", ms=V.MS_HEX, mfc=V.CIRCUIT if filled else "white", mec=V.CIRCUIT if not filled else V.BLACK, mew=0.6, zorder=4)
    d.set_xscale("log")
    d.set_yscale("log")
    V.log_axis(d.xaxis, [49, 196, 784, 3136])
    V.log_axis(d.yaxis, [1, 2, 4, 8, 16])
    d.set_xlim(35, 4500)
    d.set_ylim(1.2, 24)
    d.set_xlabel(r"Layer's own size $N_\ell$")
    d.set_ylabel(r"Connected peak $\chi$")
    V.text(d, 0.04, 0.96, r"$%s\sqrt{N_\ell}$" % V.val(NAME, "own-size coefficient, circuit", cc, SRC + "own_size.json (fit_dense_rkm.c_half)"), ha="left",
           va="top", transform=d.transAxes, size=V.FS_MIN)
    hd = [Line2D([], [], ls="", marker="s", ms=V.MS, mfc=V.CIRCUIT, mec=V.BLACK, mew=0.6, label="Visible"),
          Line2D([], [], ls="", marker="h", ms=V.MS_HEX, mfc=V.CIRCUIT, mec=V.BLACK, mew=0.6, label="Hidden"),
          Line2D([], [], ls="", marker="s", ms=V.MS, mfc="white", mec=V.CIRCUIT, mew=0.6, label="Grid protocol")]
    d.legend(handles=hd, loc="lower right", fontsize=V.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    return V.save_panel(fig, NAME + "_e")


def panel_f(FC, FS):
    fig, f = new("f", right=3.5)          # room for the last tick label
    for arm, col, ls in (("circuit", V.CIRCUIT, "-"), ("rbm_t", V.MODEL, V.DASH)):
        for s in (0, 1, 2):
            st, lin = FC[f"{arm}_s{s}__step"], FC[f"{arm}_s{s}__sig_sigma_lin_cv"]
            ok = np.isfinite(lin)
            st, lin = st[ok], lin[ok]
            q0 = lin[:5].mean()
            m = st > 0
            f.plot(st[m], lin[m] / q0, color=col, ls=ls, lw=V.LW_THIN + 0.1)
    for k in (1, 2, 3):
        mn = FS["agg"]["circuit"][f"count{k}_first"]["mean"]
        f.axvspan(mn * 0.94, mn * 1.06, color=V.GRAY_PALE, lw=0, zorder=0)
        f.text(mn, 1.04, str(k), ha="center", va="bottom", fontsize=V.FS_NOTE, fontweight="bold")
        V.val(NAME, "circuit onset %d (mean over seeds); plotted, not printed" % k, mn,
              SRC + "fashion_staircase/analysis.json (agg.circuit.count%d_first.mean)" % k, "%d")
    f.set_xscale("log")
    f.set_xlim(100, 1e5)
    f.set_ylim(0, 1.15)
    f.set_xlabel(V.L_UPD)
    f.set_ylabel(V.L_Q)
    hd = [Line2D([], [], color=V.CIRCUIT, lw=V.LW, label="RKM (3 seeds)"),
          Line2D([], [], color=V.MODEL, lw=V.LW_THIN + 0.1, ls=V.DASH, label=r"2T RBM, $\tau=2$ (%d seeds)" % FS["agg"]["rbm_t"]["n"])]
    f.legend(handles=hd, loc="lower left", fontsize=V.FS_MIN, handlelength=1.4, borderaxespad=0.2)
    z = V.npz("circuit_directions.npz")
    aw = CANVAS["f"][0][0] - PLOT["left"] - 3.5          # axes width, mm
    for j in range(3):
        x0 = 1 - (40.0 - 13.0 * j) / aw                                    # 11 x 12.5 mm insets, 2 mm apart, ending 3 mm from the axis end
        ins = f.inset_axes([x0, 0.45, 11.0 / aw, 0.38])
        img = z["U"][j]
        v = np.abs(img).max()
        ins.imshow(img, cmap=V.FEAT_CMAP, vmin=-v, vmax=v, interpolation="nearest")
        V.frame(ins)
        ins.set_title("Direction %d" % (j + 1), fontsize=V.FS_MIN, pad=1)
    return V.save_panel(fig, NAME + "_f")


def main():
    RE = V.load_json(P3 / "running_example.json")
    OWN = V.load_json(P3 / "own_size.json")
    FDR = V.load_json(P3 / "fdr_mixing.json")
    FS = V.load_json(P3 / "fashion_staircase" / "analysis.json")
    CUR = V.npz("circuit_curves.npz")
    FC = V.npz("fashion_staircase_curves.npz")
    paths = {"a": panel_a(RE, OWN), "b": panel_b(FDR), "c": panel_c(CUR, RE), "d": panel_d(RE), "e": panel_e(OWN), "f": panel_f(FC, FS)}
    V.assemble(NAME, W, H, [(paths[k], CANVAS[k][1][0], CANVAS[k][1][1]) for k in paths])


if __name__ == "__main__":
    main()
