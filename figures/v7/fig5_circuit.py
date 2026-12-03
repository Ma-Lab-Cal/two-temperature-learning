"""Fig. 4 (saved as fig5_circuit): the restricted Kirchhoff machine against the two-temperature RBM, and the transistor-level
circuit. Writes figures/out_v7/fig5_circuit.pdf.
"""
import math
import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Polygon, Rectangle, RegularPolygon

import style_final_panels as V

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v6"))
from fig6_circuit import curve, resistor  # noqa: E402  (data reader and the resistor glyph of the v6 figure)

NAME = "fig5_circuit"
P3 = V.NEW / "e4_rkm_part3"
SRC = "data/new/e4_rkm_part3/"
SRC_C = "data/v52/circuit_curves.npz"
SRC_F = "data/v6/foundry_t32.json"
W, H = 180.0, 104.0
# canvases (w, h) and their top-left positions on the page, mm (fig5_circuit_DIMENSIONS.md)
CANVAS = {"a": ((92, 50), (0, 0)), "b": ((40, 54), (0, 50)), "d": ((52, 54), (40, 50)), "c": ((88, 104), (92, 0))}
PLOT = dict(left=12.0, bottom=9.5, right=2.5, top=5.5)   # axes margins inside a data-panel canvas
PLOT_B = dict(left=11.0, bottom=9.5, right=2.0, top=5.5)
SRC_R = "data/new/e4_fig5/running_example_circuit.npz"
L_UPD = "Training update"
L_HEAT = r"Entropy production, $\sigma/\sigma_0$"
L_FLUCT = r"Layer fluctuation $\chi$"


def wire(ax, xs, ys, lw=0.55, color=V.AXIS, z=2):
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=z)


def dot(ax, x, y):
    ax.add_patch(Circle((x, y), 0.055, fc=V.AXIS, ec="none", zorder=6))


def panel_a():
    (w, h), _ = CANVAS["a"]
    fig, ax = V.panel(w, h, left=7.0, right=w - 85.0, bottom=h - 47.0, top=7.0, letter="a", box=False)   # drawing area 78 x 40 mm
    V.blank(ax, (0, 10 * 78 / 70), (0, 10 * 40 / 70))
    rows, cols = [4.55, 3.65, 2.75], [3.0, 4.75]
    x_node, x_end, y_col_top, y_hex = 1.2, 5.45, 4.9, 1.95
    for y in rows:                                   # visible rows: source, clamped node, row wire
        ax.add_patch(Circle((0.42, y), 0.22, fc="white", ec=V.AXIS, lw=0.55, zorder=5))
        ax.text(0.42, y, "V", fontsize=V.FS_MIN, ha="center", va="center", zorder=6)
        wire(ax, [0.64, x_node - 0.2], [y, y])
        ax.add_patch(Rectangle((x_node - 0.2, y - 0.2), 0.4, 0.4, fc=V.HOT, ec=V.AXIS, lw=0.5, zorder=5))
        wire(ax, [x_node + 0.2, x_end], [y, y])
    for x in cols:                                   # hidden columns, crossing the rows without contact
        wire(ax, [x, x], [y_col_top, y_hex + 0.27])
        for y in rows:                               # one conductance per crossing, row to column
            p, q = np.array((x - 0.62, y)), np.array((x, y - 0.5))
            dot(ax, *p)
            dot(ax, *q)
            resistor(ax, p, q, n=3, amp=0.075, frac=0.62, lw=0.55)
        ax.add_patch(RegularPolygon((x, y_hex), 6, radius=0.27, fc=V.COLD, ec=V.AXIS, lw=0.5, zorder=5))
        # comparator pointing down: + input from the hidden node, - input from the random threshold
        top, apex = 1.5, 0.85
        wire(ax, [x, x], [y_hex - 0.27, 1.62])
        wire(ax, [x, x - 0.15, x - 0.15], [1.62, 1.62, top])
        ax.add_patch(Polygon([[x - 0.38, top], [x + 0.38, top], [x, apex]], closed=True, fc="white", ec=V.AXIS, lw=0.6, zorder=5))
        ax.text(x - 0.15, top - 0.13, "+", fontsize=V.FS_MIN, ha="center", va="center", zorder=6)
        ax.text(x + 0.15, top - 0.13, "−", fontsize=V.FS_MIN, ha="center", va="center", zorder=6)
        wire(ax, [x + 0.15, x + 0.15, x + 0.42], [top, 1.68, 1.68])
        zz = np.linspace(-1, 1, 30)                  # threshold noise
        ax.plot(x + 0.42 + 0.2 * (zz + 1), 1.68 + 0.3 * np.exp(-zz ** 2 * 5), color=V.AXIS, lw=0.55)
        wire(ax, [x, x], [apex, 0.55])
        ax.plot([x, x + 0.18, x + 0.18, x + 0.42], [0.35, 0.35, 0.62, 0.62], color=V.COLD, lw=0.9, solid_capstyle="round")
    fs = V.FS_MIN
    ax.text(0.1, 5.0, "Visible (clamped)", fontsize=fs, ha="left", va="bottom")
    ax.text(np.mean(cols) + 0.05, 5.0, r"Conductances $G_{ij}$", fontsize=fs, ha="center", va="bottom")
    ax.text(cols[0] - 0.4, y_hex, "Hidden", fontsize=fs, ha="right", va="center")
    ax.text(cols[0] - 0.48, 1.17, "Comparator", fontsize=fs, ha="right", va="center")
    ax.text(cols[1] + 0.92, 1.72, "Random\nthreshold", fontsize=fs, ha="left", va="center", linespacing=1.1)
    ax.text(cols[1] + 0.52, 0.48, r"$\pm v_0/2$", fontsize=fs, ha="left", va="center", color=V.COLD)
    # the wiring sets the temperatures
    xr = 6.55
    ax.text(xr, 4.9, "Gain of hidden node $j$", fontsize=fs, ha="left", va="center")
    ax.text(xr, 4.3, r"$\propto\sqrt{N_v}\,/\,M_j$,  $M_j=\sum_i|G_{ij}|$", fontsize=fs, ha="left", va="center")
    ax.text(xr, 3.6, "so the layers run at", fontsize=fs, ha="left", va="center")
    ax.text(xr, 3.15, r"$T_h\propto\sqrt{N_v}$,  $T_v\propto\sqrt{N_h}$", fontsize=fs, ha="left", va="center")
    ax.text(xr, 2.45, r"$\tau=T_v/T_h=\sqrt{r}$", fontsize=V.FS_LABEL, ha="left", va="center", fontweight="bold")
    return V.save_panel(fig, NAME + "_a")


def panel_b(WT):
    (w, h), _ = CANVAS["b"]
    fig, a = V.panel(w, h, letter="b", **PLOT_B)
    xs = np.logspace(math.log10(0.18), math.log10(24), 50)
    a.plot(xs, np.sqrt(xs), color=V.AXIS, lw=V.LW, zorder=1)
    a.axhline(1, color=V.GRAY, lw=V.LW_GUIDE, ls=V.DASH, zorder=0)
    for v in WT["init_draws"].values():
        a.plot(v["n_h"] / v["n_v"], v["tau_mean"], "o", ms=V.MS + 0.4, mfc="white", mec=V.CIRCUIT, mew=0.8, zorder=3)
    for v in WT["snapshots"].values():
        r = v["n_h"] / v["n_v"]
        x = [row for row in v["rows"] if row["step"] == 300]
        if x:
            a.plot(r * 1.13, x[0]["tau_mode"], "o", ms=V.MS - 0.3, mfc=V.CIRCUIT, mec=V.GREEN_DARK, mew=V.MEW, zorder=4)
    a.set_xscale("log")
    a.set_yscale("log")
    V.log_axis(a.xaxis, [0.25, 1, 4, 16])
    V.log_axis(a.yaxis, [0.5, 1, 2, 4])
    a.set_xlim(0.18, 24)
    a.set_ylim(0.38, 5.5)
    a.set_xlabel(V.L_R)
    a.set_ylabel(r"Temperature ratio $\tau$")
    V.val(NAME, "tau from the conductance sums at N_h = 4 N_v (196, 784)", WT["init_draws"]["196_784"]["tau_mean"],
          SRC + "wired_tau.json (init_draws.196_784.tau_mean)", "%.3f")
    V.text(a, 20, 2.2, r"$\tau=\sqrt{r}$", ha="right", va="center", size=V.FS_MIN)
    V.text(a, 22, 0.92, r"$\tau=1$", ha="right", va="top", size=V.FS_MIN, color=V.GRAY)
    hd = [Line2D([], [], ls="", marker="o", ms=V.MS + 0.4, mfc="white", mec=V.CIRCUIT, mew=0.8, label="Untrained"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.3, mfc=V.CIRCUIT, mec=V.GREEN_DARK, mew=V.MEW, label="Trained")]
    a.legend(handles=hd, loc="upper left", fontsize=V.FS_MIN, handletextpad=0.1, borderaxespad=0.3, labelspacing=0.25, handlelength=1.0)
    return V.save_panel(fig, NAME + "_b")


def runs(R, arm):
    """The three seeds of one arm on their common record steps, with the layer sizes."""
    out = []
    for s in (0, 1, 2):
        n = f"mnist14_{arm}_nh784_s{s}__"
        out.append({k[len(n):]: R[k] for k in R if k.startswith(n)})
    return out


def mean_of(rs, f):
    n = min(len(r["step"]) for r in rs)
    return rs[0]["step"][:n], np.mean([f(r)[:n] for r in rs], 0)


def panel_c(R, RE):
    """Three stacked axes on one training axis: alignment, fluctuation, heat per sweep; circuit solid, model dashed."""
    (w, h), _ = CANVAS["c"]
    fig = V.panel_fig(w, h)
    left, right, top, bottom, gap = 12.0, 2.5, 5.5, 9.5, 2.5
    ah = (h - top - bottom - 2 * gap) / 3
    axs = []
    for k in range(3):
        y0 = h - top - (k + 1) * ah - k * gap
        ax = fig.add_axes([left / w, y0 / h, (w - left - right) / w, ah / h])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_linewidth(V.LW_BOX); sp.set_edgecolor(V.AXIS)
        axs.append(ax)
    fig.text(0.5 / w, 1 - 0.5 / h, "c", fontsize=V.FS_PANEL, fontweight="bold", ha="left", va="top", color="black")
    C, M = runs(R, "paper"), runs(R, "rbm_y1")
    sty = {"paper": dict(ls="-", lw=V.LW), "rbm_y1": dict(ls=V.DASH, lw=V.LW_THIN + 0.15)}
    a1, a2, a3 = axs
    for arm, rs in (("paper", C), ("rbm_y1", M)):
        # alignment of each layer's state with the learned pattern: |m| per spin times sqrt(N), a cosine between 0 and 1
        st, av = mean_of(rs, lambda r: r["mabs_u1"] * np.sqrt(r["nv"]))
        _, ah_ = mean_of(rs, lambda r: r["mabsh_u1"] * np.sqrt(r["nh"]))
        a1.plot(st, ah_, color=V.COLD, **sty[arm]); a1.plot(st, av, color=V.HOT, **sty[arm])
        _, cv = mean_of(rs, lambda r: r["chiabs_u1"] * r["nv"])
        _, ch = mean_of(rs, lambda r: r["chiabsh_u1"] * r["nh"])
        a2.plot(st, ch, color=V.COLD, **sty[arm]); a2.plot(st, cv, color=V.HOT, **sty[arm])
        _, q = mean_of(rs, lambda r: r["sig_sigma_lin_cv"] / r["sig_sigma_lin_cv"][:5].mean())
        a3.plot(st, q, color=V.CIRCUIT if arm == "paper" else V.MODEL, **sty[arm])
        if arm == "paper":
            V.val(NAME, "alignment at the end, circuit, visible", float(av[-1]), SRC_R + " (mean over 3 seeds of mabs_u1*sqrt(n_v), last row)", "%.2f")
            V.val(NAME, "alignment at the end, circuit, hidden", float(ah_[-1]), SRC_R + " (mean over 3 seeds of mabsh_u1*sqrt(n_h), last row)", "%.2f")
        lab = "circuit" if arm == "paper" else "model"
        for x in (1000, 10000, 100000):
            V.val(NAME, "heat per sweep Q/Q0 at update %d, %s (plotted, not printed)" % (x, lab), float(np.interp(x, st, q)),
                  SRC_R + " (sig_sigma_lin_cv / mean of first 5 rows, mean of 3 seeds)", "%.3f")
    pk = RE["m14_h784|paper"]["agg"]["peak_step"]["mean"]
    V.val(NAME, "onset update, circuit (mean chi peak of 3 seeds)", pk, SRC + "running_example.json (m14_h784|paper, peak_step)", "%.0f")
    for ax in axs:
        ax.axvline(pk, color=V.GRAY, lw=V.LW_GUIDE, ls=V.DASH, zorder=0)
        ax.set_xscale("log")
        ax.set_xlim(10, 1.2e5)
    for ax in (a1, a2):
        ax.tick_params(labelbottom=False)
    a3.set_xlabel(L_UPD)
    a1.set_ylim(0, 1.0); a1.set_yticks([0, 0.5, 1.0]); a1.set_ylabel("Alignment")
    a2.set_ylim(0, 9.5); a2.set_yticks([0, 4, 8]); a2.set_ylabel(r"Fluctuation $\chi$")
    a3.set_ylim(0, 1.08); a3.set_yticks([0, 0.5, 1.0]); a3.set_ylabel(L_HEAT)
    for ax in axs:
        ax.yaxis.set_label_coords(-7.0 / (w - left - right), 0.5)
    V.text(a1, pk * 0.9, 0.93, "Onset", ha="right", va="top", size=V.FS_MIN, color=V.GRAY)
    V.text(a1, 400, 0.5, "Hidden (colder)", color=V.COLD, ha="center", va="top", size=V.FS_MIN)
    V.text(a1, 400, 0.87, "Visible (hotter)", color=V.HOT, ha="center", va="bottom", size=V.FS_MIN)
    a_c = RE["m14_h784|paper"]["agg"]["chi_h_over_chi_v"]["mean"]
    a_2 = RE["m14_h784|rbm_y1"]["agg"]["chi_h_over_chi_v"]["mean"]
    sc = V.val(NAME, "chi_h/chi_v, circuit", a_c, SRC + "running_example.json (m14_h784|paper, chi_h_over_chi_v.mean)", "%.2f")
    sm = V.val(NAME, "chi_h/chi_v, two-temperature RBM", a_2, SRC + "running_example.json (m14_h784|rbm_y1, chi_h_over_chi_v.mean)", "%.2f")
    V.text(a2, 0.97, 0.62, r"Peak $\chi_h/\chi_v$", ha="right", va="center", transform=a2.transAxes, size=V.FS_MIN)
    V.text(a2, 0.97, 0.50, "RKM " + sc, ha="right", va="center", transform=a2.transAxes, size=V.FS_MIN, color=V.GREEN_DARK)
    V.text(a2, 0.97, 0.38, "model " + sm, ha="right", va="center", transform=a2.transAxes, size=V.FS_MIN, color=V.MODEL)
    hd = [Line2D([], [], color=V.AXIS, lw=V.LW, label="RKM"), Line2D([], [], color=V.AXIS, lw=V.LW_THIN + 0.15, ls=V.DASH, label="Model")]
    a2.legend(handles=hd, loc="upper right", fontsize=V.FS_MIN, handlelength=1.6, borderaxespad=0.3, ncol=2, columnspacing=1.0)
    hd = [Line2D([], [], color=V.CIRCUIT, lw=V.LW, label="RKM"), Line2D([], [], color=V.MODEL, lw=V.LW_THIN + 0.15, ls=V.DASH, label="Model")]
    a3.legend(handles=hd, loc="upper right", fontsize=V.FS_MIN, handlelength=1.6, borderaxespad=0.3, ncol=2, columnspacing=1.0)
    return V.save_panel(fig, NAME + "_c")


def panel_d():
    (w, h), _ = CANVAS["d"]
    fig, f = V.panel(w, h, letter="d", **PLOT)
    F = V.load_json(V.V6DATA / "foundry_t32.json")
    lab = {"24x8": (1900, 0.73, "bottom"), "8x24": (1000, 0.42, "top"), "16x16": (1000, 0.12, "top")}
    for sh in ("24x8", "8x24", "16x16"):
        D = F["shapes"][sh]
        cs = np.array(D["chain_step"], float)
        ch = np.array([np.nan if x is None else x for x in D["chain_heat"]], float)
        ok = np.isfinite(ch)
        f.plot(cs[ok], ch[ok], color=V.MODEL, lw=V.LW_THIN + 0.1, zorder=2)
        f.plot(D["step"], D["phys_sig_sigma_lin_cv"], "o", ms=V.MS - 0.4, mfc=V.CIRCUIT, mec=V.GREEN_DARK, mew=V.MEW, zorder=4)
        nv, nh = sh.split("x")
        x, y, va = lab[sh]
        V.text(f, x, y, "(%s, %s)" % (nv, nh), ha="center", va=va, size=V.FS_MIN)
        r = np.array(D["phys_sig_sigma_lin_cv"]) / np.array(D["sig_sigma_lin_cv"])
        V.val(NAME, "heat per sweep, transistor / chain, %s (mean over checkpoints)" % sh, float(r.mean()),
              SRC_F + " (shapes.%s phys_sig_sigma_lin_cv / sig_sigma_lin_cv)" % sh, "%.3f")
    f.set_xlim(-150, 3150)
    f.set_xticks([0, 1000, 2000, 3000])
    f.set_ylim(0, 1.0)
    f.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    f.set_xlabel(L_UPD)
    f.set_ylabel("Entropy production per sweep (nats)")
    hd = [Line2D([], [], color=V.MODEL, lw=V.LW_THIN + 0.1, label="Comparator model"),
          Line2D([], [], ls="", marker="o", ms=V.MS - 0.4, mfc=V.CIRCUIT, mec=V.GREEN_DARK, mew=V.MEW, label="Transistor level")]
    f.legend(handles=hd, loc="upper left", fontsize=V.FS_MIN, handlelength=1.4, borderaxespad=0.3, labelspacing=0.2)
    return V.save_panel(fig, NAME + "_d")


def main():
    RE = V.load_json(P3 / "running_example.json")
    WT = V.load_json(P3 / "wired_tau.json")
    R = dict(np.load(V.NEW / "e4_fig5" / "running_example_circuit.npz"))
    paths = {"a": panel_a(), "b": panel_b(WT), "c": panel_c(R, RE), "d": panel_d()}
    V.assemble(NAME, W, H, [(paths[k], CANVAS[k][1][0], CANVAS[k][1][1]) for k in paths])
    V.write_numbers(NAME) if hasattr(V, "write_numbers") else None


if __name__ == "__main__":
    main()
