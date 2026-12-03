"""Mean-field panel helpers (Binder cumulant and exponents) used by si_mf_class.
"""
import math

import numpy as np
from matplotlib.lines import Line2D

import style as S

NAME = "fig2_transition"
ARMS = [("rbm_y0p25", 0.5), ("rbm_y1", 2.0), ("rbm_y4", 8.0)]
SRC_RUN = "data/v52/run_m14_<arm>.npz"
SRC_SCAN = "data/v52/scan_m14_rbm_y1.npz"
SRC_CURV = "data/v52/general2t_curves.json"
SRC_RE = "data/new/e4_rkm_part3/running_example.json"
SRC_MF = "data/new/e4_mf_class/fss_summary.json"
SRC_V6B = "data/v6/binder_probit_t2_r4.json"
CW = 0.2705


def cloud(ax, H, ev, eh, lim, gamma=0.45):
    H = H.astype(float).T
    ax.imshow((H / max(H.max(), 1)) ** gamma, origin="lower", extent=(ev[0], ev[-1], eh[0], eh[-1]), cmap=S.CLOUD_CMAP, aspect="auto",
              interpolation="bilinear")
    ax.set_xlim(-lim[0], lim[0])
    ax.set_ylim(-lim[1], lim[1])


def panel_a(fig, run, Sc):
    d = run["rbm_y1"]
    ip = int(np.nanargmax(np.sqrt(d["chiv"] * d["chih"])))
    tp = float(d["steps"][ip])
    X0, W, G = 14.0, 16.0, 3.0
    for j, t in enumerate((tp * 0.5, tp * 0.9, tp, tp * 2.0)):
        x0 = X0 + j * (W + G)
        i = int(np.argmin(np.abs(d["steps"] - t)))
        k = int(np.argmin(np.abs(Sc["steps"] - t)))
        im = S.axmm(fig, x0, 9, W, W)
        u = d["U1"][i].astype(float)
        v = np.percentile(np.abs(u), 99)
        im.imshow(u, cmap=S.FEAT_CMAP, vmin=-v, vmax=v, interpolation="nearest")
        S.frame(im)
        st = int(Sc["steps"][k])
        im.set_title(("Update %d" % st) + ("\n(peak)" if abs(st - tp) < 3 else ""), fontsize=S.FS_NOTE, pad=2, linespacing=1.0)
        ax = S.axmm(fig, x0, 27, W, 16)
        cloud(ax, Sc["H2"][k], Sc["edges_v"], Sc["edges_h"], (14, 28))
        S.frame(ax)
        ax.set_xticks([-10, 0, 10])
        ax.set_yticks([-20, 0, 20])
        if j == 0:
            ax.set_ylabel(r"$M_h$", labelpad=1)
            im.set_ylabel("Direction", labelpad=2)
        else:
            ax.set_yticklabels([])
        ax.set_xlabel(r"$M_v$", labelpad=1)
    S.val(NAME, "peak update of the running example", tp, SRC_RUN.replace("<arm>", "rbm_y1") + " (argmax sqrt(chiv*chih))", "%d")
    S.letter(fig, 2, 2, "a")


def panel_b(fig, run):
    X0, W, DX = 101, 24.0, 27.0
    for j, (arm, tau) in enumerate(ARMS):
        r = run[arm]
        cv_, ch_ = S.layer_colors(tau)
        ax = S.axmm(fig, X0 + j * DX, 9, W, 34)
        ok = (r["steps"] >= 5) & (r["steps"] <= 2000)
        ax.plot(r["steps"][ok], r["chiv"][ok], color=cv_, lw=S.LW)
        ax.plot(r["steps"][ok], r["chih"][ok], color=ch_, lw=S.LW, ls=S.DASH)
        ax.set_xscale("log")
        ax.set_xlim(5, 2000)
        ax.set_ylim(0, 19)
        S.log_axis(ax.xaxis, [10, 100, 1000], ["10", r"$10^2$", r"$10^3$"])
        ax.set_yticks([0, 5, 10, 15])
        iv, ih = int(np.nanargmax(r["chiv"])), int(np.nanargmax(r["chih"]))
        ratio = float(r["chih"][ih] / r["chiv"][iv])
        txt = r"$\chi_h/\chi_v=%s$" % S.val(NAME, "chi_h/chi_v at tau=%s" % S.tau_label(tau), ratio, SRC_RUN.replace("<arm>", arm) + " (peak chih / peak chiv)", "%.1f")
        S.text(ax, 0.04, 0.96, txt, ha="left", va="top", transform=ax.transAxes)
        S.head(ax, r"$\tau=%s$" % S.tau_label(tau))
        if j == 0:
            ax.set_ylabel(S.L_CHI)
        else:
            ax.set_yticklabels([])
        if j == 1:
            ax.set_xlabel(S.L_UPD)
        P = S.npz(f"peak_m14_{arm}.npz")
        ins = ax.inset_axes([0.60, 0.42, 0.38, 0.48])
        cloud(ins, P["H"], P["edges_v"], P["edges_h"], (20, 28))
        S.frame(ins, lw=0.5)
        if j == 0:
            ins.set_xlabel(r"$M_v$", fontsize=S.FS_MIN, labelpad=0.5)
            ins.set_ylabel(r"$M_h$", fontsize=S.FS_MIN, labelpad=0.5)
        if j == 0:
            h = [Line2D([], [], color=S.INK, lw=S.LW, label="Visible"), Line2D([], [], color=S.INK, lw=S.LW, ls=S.DASH, label="Hidden")]
        elif j == 1:
            h = [Line2D([], [], color=S.COLD, lw=1.6, label="Colder"), Line2D([], [], color=S.HOT, lw=1.6, label="Hotter")]
        else:
            h = None
        if h:
            ax.legend(handles=h, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=S.FS_MIN, handlelength=1.4, borderaxespad=0.1, labelspacing=0.2)
    S.letter(fig, 90, 2, "b")


def panel_c(fig):
    ax = S.axmm(fig, 14, 61, 33, 33)
    C = S.general2t_curves()
    for r in C:
        if r["arm"] == "rbm_1t":
            continue
        on = r["arm"] == "rbm_y1"
        ax.plot(r["tau"] * (1.0 if on else 1.0), r["ph"] / r["pv"], "o", ms=S.MS - (0 if on else 0.3), mfc=S.INK if on else "white", mec=S.INK,
                mew=S.RUN_MEW if r["ex"] else (S.MEW if on else 0.6), zorder=4 if on else 3)
    RE = S.load_json(S.PAPERS / "data" / "new" / "e4_rkm_part3" / "running_example.json")
    tau_c = {"m7_h49": 1, "m7_h196": 2, "m7_h784": 4, "m14_h196": 1, "m14_h784": 2}
    for k, t in tau_c.items():
        ax.plot(t * 1.09, RE[f"{k}|paper"]["agg"]["chi_h_over_chi_v"]["mean"], "D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, zorder=5)
    tt = np.array([0.18, 22])
    ax.plot(tt, tt, color=S.BLACK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.18, 22)
    ax.set_ylim(0.18, 22)
    ticks = [1 / 4, 1, 4, 16]
    S.log_axis(ax.xaxis, ticks, ["1/4", "1", "4", "16"])
    S.log_axis(ax.yaxis, ticks, ["1/4", "1", "4", "16"])
    ax.set_aspect("equal")
    ax.set_xlabel(S.L_TAU)
    ax.set_ylabel(S.L_RATIO + " at the peak")
    h = [Line2D([], [], ls="", marker="o", ms=S.MS, mfc=S.INK, mec=S.INK, label=r"2T RBM, $\tau=\sqrt{r}$"),
         Line2D([], [], ls="", marker="o", ms=S.MS - 0.3, mfc="white", mec=S.INK, mew=0.6, label=r"2T RBM, $\tau\neq\sqrt{r}$"),
         Line2D([], [], ls="", marker="D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, label="Circuit")]
    ax.legend(handles=h, loc="upper left", fontsize=S.FS_MIN, handletextpad=0.1, borderaxespad=0.1, labelspacing=0.2)
    S.text(ax, 13, 19, r"$\chi_h/\chi_v=\tau$", ha="right", va="center", size=S.FS_MIN)
    n = len([r for r in C if r["arm"] != "rbm_1t"])
    S.val(NAME, "two-temperature RBMs in c", n, SRC_CURV + " (arms other than rbm_1t)", "%d")
    S.letter(fig, 2, 57, "c")


def panel_de(fig):
    B = S.load_json(S.PAPERS / "data" / "v6" / "binder_probit_t2_r4.json")
    d = S.axmm(fig, 66, 61, 60, 33)
    sizes = [250, 2000, 10000, 100000, 1000000]
    for i, N in enumerate(sizes):
        r = [x for x in B["rows"] if x["N"] == N][0]
        col = mpl_gray(0.35 + 0.65 * i / (len(sizes) - 1))
        g = np.array(r["g"])
        d.plot(g, r["Uv"], color=col, lw=S.LW, label=(r"$N_*=%s$" % fmt_n(N)))
    d.axhline(B["U_star"], color=S.BLACK, lw=S.LW_GUIDE, ls=S.DOT, zorder=0)
    d.axvline(1.0, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DOT, zorder=0)
    S.text(d, 0.845, B["U_star"] + 0.012, "Curie-Weiss %s" % S.val(NAME, "Curie-Weiss Binder value", B["U_star"], SRC_V6B + " (U_star)", "%.4f"),
           ha="left", va="bottom", size=S.FS_MIN)
    d.set_xlim(0.84, 1.16)
    d.set_ylim(0, 0.66)
    d.set_xlabel(r"Loop gain $g=K_hK_v$")
    d.set_ylabel(r"Binder cumulant $U$")
    leg = d.legend(loc="lower right", fontsize=S.FS_MIN, handlelength=1.3, borderaxespad=0.1, labelspacing=0.15, ncol=1)
    S.text(d, 0.03, 0.95, r"Probit, $\tau=2$, $r=4$" + "\nvisible layer", ha="left", va="top", size=S.FS_MIN, transform=d.transAxes, linespacing=1.1)
    S.letter(fig, 55, 57, "d")
    # e: the four finite-size exponents over their mean-field values, all 36 machines
    F = S.load_json(S.PAPERS / "data" / "new" / "e4_mf_class" / "fss_summary.json")
    e = S.axmm(fig, 145, 61, 36, 33)
    keys = [("exp_peak_v", 0.5, r"$\chi$ peak"), ("exp_mabs_v", -0.25, r"$\langle|m|\rangle$"), ("exp_shift_v", -0.5, "Shift"), ("exp_width_v", -0.5, "Width")]
    for i, (k, mf, lab) in enumerate(keys):
        for c in F:
            col = S.LOGISTIC if c["law"] == "logistic" else S.INK
            e.plot(i + (0.12 if c["law"] == "logistic" else -0.12) + 0.06 * math.log2(c["tau"]) / 4, c["fits"][k]["value"] / mf, "o", ms=1.6, mfc=col, mec="none",
                   alpha=0.8, zorder=3)
        vals = np.array([c["fits"][k]["value"] / mf for c in F])
        S.val(NAME, "%s / mean-field, range over 36 machines" % k, "%.3f to %.3f" % (vals.min(), vals.max()), SRC_MF + " (fits.%s.value / %g)" % (k, mf), "%s")
    e.axhline(1.0, color=S.BLACK, lw=S.LW_GUIDE, ls=S.DASH, zorder=1)
    e.set_xticks(range(4))
    e.set_xticklabels([k[2] for k in keys], fontsize=S.FS_MIN)
    e.set_xlim(-0.5, 3.5)
    e.set_ylim(0.9, 1.1)
    e.set_yticks([0.9, 0.95, 1.0, 1.05, 1.1])
    e.set_ylabel("Exponent / mean-field value")
    h = [Line2D([], [], ls="", marker="o", ms=2.2, mfc=S.INK, mec="none", label="Probit"), Line2D([], [], ls="", marker="o", ms=2.2, mfc=S.LOGISTIC, mec="none", label="Logistic")]
    e.legend(handles=h, loc="upper right", fontsize=S.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.15)
    S.val(NAME, "machines in e", len(F), SRC_MF, "%d")
    S.letter(fig, 133, 57, "e")


def mpl_gray(t):
    import matplotlib as mpl
    return mpl.colormaps["Greys"](t)


def fmt_n(N):
    e = int(math.floor(math.log10(N) + 1e-9))
    m = N / 10 ** e
    return r"10^{%d}" % e if abs(m - 1) < 1e-9 else r"%g\times10^{%d}" % (m, e)


def main():
    fig = S.figure(102)
    run = {arm: S.npz(f"run_m14_{arm}.npz") for arm, _ in ARMS}
    Sc = S.npz("scan_m14_rbm_y1.npz")
    panel_a(fig, run, Sc)
    panel_b(fig, run)
    panel_c(fig)
    panel_de(fig)
    return S.save(fig, NAME)


if __name__ == "__main__":
    main()
