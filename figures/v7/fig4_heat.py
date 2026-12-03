"""Fig. 3 (saved as fig4_heat): heat conduction between the layers over training, for the logistic two-temperature RBM (196 visible x 784
hidden, 14 x 14 binarized MNIST, tau = 2; data/v8_logistic). Writes figures/out_v7/fig4_heat.pdf.
"""
import numpy as np
from matplotlib import colors
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D

import style_v7_fig34 as S
import style_v7 as _SV
import style_final as F
import style_uniform as U

U.unify_modules(_SV, S)

NAME = "fig4_heat"
ARM, TAU = "rbm_y1", 2.0
DATA_DIR = S.DATA.parent / "v8_logistic"     # the logistic MNIST machine (data/v8_logistic), the machine of main Fig. 3
SRC_RUN = "data/v8_logistic/run_m14_rbm_y1.npz"
SRC_SCAN = "data/v8_logistic/scan_m14_rbm_y1.npz"
SRC_TH = "data/v8_logistic/heat_theory.json (runs.rbm_y1)"


def load_npz(name):
    z = np.load(DATA_DIR / name, allow_pickle=False)
    return {k: z[k] for k in z.files}
H = 54.0
WA, WB, WC = 56.0, 62.0, 62.0
BOX = (12.0, 9.5, 2.5, 3.0)
L_HEAT = "Heat per sweep (start = 1)"
T_LEARNED = 2000
COL = S.tau_color(TAU)


def panel_a(Sx):
    fig, _ = S.panel(WA, H)
    picks = [int(np.argmin(np.abs(Sx["steps"] - t))) for t in (0, T_LEARNED)]
    heads = ["Before onset", "After learning"]
    L0v, L0h = Sx["Lv"][0].mean(), Sx["Lh"][0].mean()
    X0, D, A = 9.5, 23.5, 18.0
    yv = H - 6.0 - A
    yh = yv - 1.5 - A
    for j, k in enumerate(picks):
        a1 = S.add_mm(fig, WA, H, X0 + j * D, yv, A, A)
        a1.imshow(Sx["Lv"][k].reshape(14, 14) / L0v, cmap=S.HEAT_CMAP, vmin=0, vmax=1.6, interpolation="nearest")
        S.image_frame(a1)
        a2 = S.add_mm(fig, WA, H, X0 + j * D, yh, A, A)
        a2.imshow((Sx["Lh"][k] / L0h).reshape(28, 28), cmap=S.HEAT_CMAP, vmin=0, vmax=1.6, interpolation="nearest")
        S.image_frame(a2)
        st = int(Sx["steps"][k])
        S.val(NAME, "a: update shown, %s (printed)" % heads[j], st, SRC_SCAN + " (steps)", "%d")
        S.val(NAME, "a: total heat L/L_0 at update %d (not printed)" % st, float(Sx["L"][k] / Sx["L"][0]), SRC_SCAN + " (L / L[0])")
        a1.set_title("%s\n(update %s)" % (heads[j], "{:,}".format(st)), fontsize=S.FS_NOTE, pad=2.0, linespacing=1.05)
        if j == 0:
            a1.set_ylabel("Pixels", labelpad=2, fontsize=S.FS_LABEL)
            a2.set_ylabel("Hidden units", labelpad=2, fontsize=S.FS_LABEL)
    cax = S.add_mm(fig, WA, H, X0, yh - 4.0, D + A, 1.4)
    cb = fig.colorbar(ScalarMappable(norm=colors.Normalize(0, 1.6), cmap=S.HEAT_CMAP), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1, 1.5])
    cb.ax.tick_params(labelsize=S.FS_TICK, length=1.5, width=0.4, pad=1, colors=S.AXIS_COLOR)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(S.AXIS_COLOR)
    cb.set_label("Heat carried by each unit (start = 1)", fontsize=S.FS_LABEL, labelpad=1.5)
    return S.save_panel(fig, "fig4_a")


def kink_update(r, wc):
    """First update at which the effective coupling reaches w_c (w_eff rises monotonically through the onset)."""
    s, w = r["steps"], r["w"]
    i = int(np.argmax(w >= wc))
    return float(np.interp(wc, w[i - 1:i + 1], s[i - 1:i + 1]))


def panel_b(r, th):
    fig, b = S.panel(WB, H, BOX)
    ok = r["steps"] > 0
    b.plot(r["steps"][ok], r["Q"][ok], color=COL, lw=S.LW + 0.2, zorder=3)
    P = [p for p in th["points"] if p["step"] > 0]
    P = [p for k, p in enumerate(P) if p["step"] <= 200 or k % 4 == 0]
    b.plot([p["step"] for p in P], [p["Q_theory"] for p in P], "o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.INK, mew=0.5, zorder=4)
    tk = kink_update(r, th["w_c"])
    S.val(NAME, "b: update where w_eff reaches the predicted w_c (dashed line, not printed)", tk, SRC_RUN + " (w) + " + SRC_TH + " (w_c)", "%.0f")
    S.val(NAME, "b: predicted w_c (not printed)", th["w_c"], SRC_TH + " (w_c)", "%.3f")
    b.axvline(tk, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    b.text(tk * 1.12, 0.06, "predicted\nonset", ha="left", va="bottom", fontsize=S.FS_NOTE, color=S.GRAY, linespacing=1.0)
    for t in (300, 3000, 30000):
        i = int(np.argmin(np.abs(r["steps"] - t)))
        S.val(NAME, "b: measured heat at update %d (not printed)" % t, r["Q"][i], SRC_RUN + " (Qlin / Qlin[0])")
    b.set_xscale("log")
    b.set_xlim(5, 3.5e4)
    b.set_ylim(0, 1.1)
    b.set_xlabel(S.L_UPD)
    b.set_ylabel(L_HEAT)
    h = [Line2D([], [], color=COL, lw=S.LW + 0.2, label="Measured"),
         Line2D([], [], ls="", marker="o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.INK, mew=0.5, label="Conduction law")]
    b.legend(handles=h, loc="upper right", fontsize=S.FS_NOTE, handlelength=1.4)
    return S.save_panel(fig, "fig4_b")


def panel_c(r, th):
    fig, c = S.panel(WC, H, BOX)
    ok = np.isfinite(r["e"]) & (r["steps"] > 0)
    c.plot(r["e"][ok], r["Q"][ok], color=COL, lw=S.LW + 0.2, zorder=3)
    P = [p for p in th["points"] if p["step"] > 0]
    P = [p for k, p in enumerate(P) if p["step"] <= 200 or k % 4 == 0]
    c.plot([p["e"] for p in P], [p["Q_theory"] for p in P], "o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.INK, mew=0.5, zorder=4)
    tk = kink_update(r, th["w_c"])
    ek = float(np.interp(tk, r["steps"], r["e"]))
    qk = float(np.interp(tk, r["steps"], r["Q"]))
    S.val(NAME, "c: learned order e at the predicted kink (not printed)", ek, SRC_RUN + " (e at the update of b)", "%.3f")
    c.plot(ek, qk, marker="v", ms=S.MS + 0.6, mfc=S.HOT, mec=S.BLACK, mew=S.MEW, ls="", zorder=6)
    ins = c.inset_axes([0.47, 0.50, 0.49, 0.44])
    S.box(ins)
    m = ok & (r["e"] < 0.1)
    ins.plot(r["e"][m], r["Q"][m], color=COL, lw=S.LW + 0.2, zorder=3)
    Pz = [p for p in th["points"] if p["e"] < 0.1]
    ins.plot([p["e"] for p in Pz], [p["Q_theory"] for p in Pz], "o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.INK, mew=0.5, zorder=4)
    ins.axvline(ek, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    ins.plot(ek, qk, marker="v", ms=S.MS + 0.6, mfc=S.HOT, mec=S.BLACK, mew=S.MEW, ls="", zorder=6)
    ins.set_xlim(0, 0.08)
    ins.set_ylim(0.75, 1.03)
    ins.set_xticks([0, 0.04, 0.08])
    ins.set_yticks([0.8, 0.9, 1.0])
    ins.tick_params(labelsize=S.FS_NOTE, length=1.5, pad=1)
    ins.text(ek + 0.004, 0.77, "predicted kink", ha="left", va="bottom", fontsize=S.FS_NOTE, color=S.GRAY)
    c.indicate_inset([0, 0.75, 0.08, 0.28], ins, edgecolor=S.GRAY, lw=0.4, alpha=1)
    c.set_xlim(0, 0.8)
    c.set_ylim(0, 1.1)
    c.set_xlabel(r"Learned order $e$")
    c.set_ylabel(L_HEAT)
    h = [Line2D([], [], color=COL, lw=S.LW + 0.2, label="Measured"),
         Line2D([], [], ls="", marker="o", ms=S.MS_SMALL + 0.3, mfc="white", mec=S.INK, mew=0.5, label="Conduction law")]
    c.legend(handles=h, loc="lower left", fontsize=S.FS_NOTE, handlelength=1.4)
    return S.save_panel(fig, "fig4_c")


def main():
    r = load_npz("run_m14_rbm_y1.npz")
    r["Q"] = r["Qlin"] / r["Qlin"][0]
    Sx = load_npz("scan_m14_rbm_y1.npz")
    th = S.load_json(DATA_DIR / "heat_theory.json")["runs"][ARM]
    w = panel_a(Sx) + panel_b(r, th) + panel_c(r, th)
    S.dump_numbers(NAME)
    S.assemble(NAME, S.PAGE_W, H, [("fig4_a", 0, 0), ("fig4_b", WA, 0), ("fig4_c", WA + WB, 0)],
               [("a", 0.5, 0.5), ("b", WA + 0.5, 0.5), ("c", WA + WB + 0.5, 0.5)])
    return w


if __name__ == "__main__":
    main()
