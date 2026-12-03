"""Circuit curve reader and resistor glyph used by fig5_circuit.
"""
import math

import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, Rectangle, RegularPolygon
from matplotlib.lines import Line2D

import style as S

NAME = "fig6_circuit"
P3 = S.NEW / "e4_rkm_part3"
SRC = "data/new/e4_rkm_part3/"
SRC_CUR = "data/v52/circuit_curves.npz"
SRC_F = "data/v6/foundry_t32.json"


def curve(CUR, arm, s):
    n = f"mnist14_{arm}_nh784_s{s}"
    return {k: CUR[f"{n}__{k}"] for k in ("step", "chiabs_u1", "chiabsh_u1", "weff_u1", "sig_sigma_lin_cv", "e_tot")}, int(CUR[f"{n}__nv"]), int(CUR[f"{n}__nh"])


def ratio_points(RE, OWN):
    pts = []
    for key, tau in (("m7_h49", 1), ("m7_h196", 2), ("m7_h784", 4), ("m14_h196", 1), ("m14_h784", 2)):
        for arm, mach in (("paper", "circuit"), ("rbm_y1", "2t")):
            pts.append((tau, RE[f"{key}|{arm}"]["agg"]["chi_h_over_chi_v"]["mean"], mach, "grid"))
    for k, v in OWN["machines"].items():
        if v["protocol"] == "dense":
            pts.append((v["tau"], v["chi_h"] / v["chi_v"], "circuit" if v["machine"] == "rkm" else v["machine"], "dense"))
    return pts


def resistor(ax, p, q, n=6, amp=0.16, lw=0.6, frac=0.36):
    p, q = np.array(p, float), np.array(q, float)
    v = q - p
    L = np.hypot(*v)
    u = v / L
    nrm = np.array([-u[1], u[0]])
    a, b = 0.5 - frac / 2, 0.5 + frac / 2
    pts = [p, p + a * v]
    for i in range(1, 2 * n):
        pts.append(p + (a + (b - a) * i / (2 * n)) * v + nrm * amp * (1 if i % 2 else -1))
    pts += [p + b * v, q]
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], color=S.BLACK, lw=lw, solid_joinstyle="miter", zorder=2)


def panel_a(fig):
    W, H = 70.0, 40.0
    ax = S.axmm(fig, 1, 5, W, H)
    S.blank(ax, (0, 10), (0, 10 * H / W))
    yv = [4.55, 2.85, 1.15]
    yh = [3.7, 2.0]
    xv, xh = 1.55, 5.3
    for i, y in enumerate(yv):
        for j, z in enumerate(yh):
            p0, q0 = np.array((xv + 0.25, y)), np.array((xh - 0.28, z))
            c = 0.33 + 0.32 * j
            v = q0 - p0
            resistor(ax, p0 + (c - 0.13) * v, p0 + (c + 0.13) * v, n=3, amp=0.09, frac=0.8, lw=0.55)
            ax.plot([p0[0], (p0 + (c - 0.13) * v)[0]], [p0[1], (p0 + (c - 0.13) * v)[1]], color=S.BLACK, lw=0.55, zorder=2)
            ax.plot([(p0 + (c + 0.13) * v)[0], q0[0]], [(p0 + (c + 0.13) * v)[1], q0[1]], color=S.BLACK, lw=0.55, zorder=2)
    for y in yv:
        ax.add_patch(Rectangle((xv - 0.25, y - 0.25), 0.5, 0.5, fc=S.HOT, ec=S.BLACK, lw=0.5, zorder=5))
        ax.add_patch(Circle((0.45, y), 0.24, fc="white", ec=S.BLACK, lw=0.5, zorder=5))
        ax.text(0.45, y, "V", fontsize=S.FS_MIN, ha="center", va="center", zorder=6)
        ax.plot([0.69, xv - 0.25], [y, y], color=S.BLACK, lw=0.55, zorder=3)
    for z in yh:
        ax.add_patch(RegularPolygon((xh, z), 6, radius=0.31, fc=S.COLD, ec=S.BLACK, lw=0.5, zorder=5))
        ax.plot([xh + 0.31, 6.2], [z, z], color=S.BLACK, lw=0.55)
        ax.add_patch(Polygon([[6.2, z - 0.45], [6.2, z + 0.45], [7.1, z]], closed=True, fc="white", ec=S.BLACK, lw=0.6, zorder=5))
        ax.text(6.27, z + 0.22, "+", fontsize=S.FS_MIN, va="center", ha="left")
        ax.text(6.27, z - 0.22, "\u2212", fontsize=S.FS_MIN, va="center", ha="left")
        ax.plot([5.95, 6.2], [z - 0.22, z - 0.22], color=S.BLACK, lw=0.55)
        ax.plot([5.95, 5.95], [z - 0.22, z - 0.62], color=S.BLACK, lw=0.55)
        zz = np.linspace(-1, 1, 30)
        ax.plot(5.95 + 0.22 * zz, z - 1.0 + 0.32 * np.exp(-zz ** 2 * 5), color=S.BLACK, lw=0.55)
        ax.plot([7.1, 7.45], [z, z], color=S.BLACK, lw=0.55)
        ax.plot([7.45, 7.7, 7.7, 8.0], [z - 0.22, z - 0.22, z + 0.22, z + 0.22], color=S.COLD, lw=0.9)
    ax.text(0.15, 5.0, "Visible (clamped)", fontsize=S.FS_MIN, ha="left", va="bottom")
    ax.text(3.75, 5.0, r"Conductances $G_{ij}$", fontsize=S.FS_MIN, ha="center", va="bottom")
    ax.text(xh, 4.15, "Hidden", fontsize=S.FS_MIN, ha="center", va="bottom")
    ax.text(6.65, 4.3, "Comparator", fontsize=S.FS_MIN, ha="center", va="bottom")
    ax.text(5.95, 0.85, "Random threshold", fontsize=S.FS_MIN, ha="center", va="top")
    ax.text(8.15, 2.85, r"$\pm v_0/2$", fontsize=S.FS_MIN, ha="left", va="center", color=S.COLD)
    ax.text(8.15, 4.45, r"Gain $\propto\sqrt{N_v}/M_j$" + "\n" + r"$M_j=\sum_i|G_{ij}|$", fontsize=S.FS_MIN, ha="left", va="top", linespacing=1.3)
    S.letter(fig, 1, 2, "a")


def panel_b(fig, WT):
    a = S.axmm(fig, 86, 7, 36, 34)
    xs = np.logspace(math.log10(0.18), math.log10(24), 50)
    a.plot(xs, np.sqrt(xs), color=S.BLACK, lw=S.LW, zorder=1)
    a.axhline(1, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    for k, v in WT["init_draws"].items():
        a.plot(v["n_h"] / v["n_v"], v["tau_mean"], "o", ms=S.MS + 0.3, mfc="white", mec=S.CIRCUIT, mew=0.8, zorder=3)
    for k, v in WT["snapshots"].items():
        r = v["n_h"] / v["n_v"]
        x = [row for row in v["rows"] if row["step"] == 300]
        if x:
            a.plot(r * 1.12, x[0]["tau_mode"], "D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, zorder=4)
    a.set_xscale("log")
    a.set_yscale("log")
    S.log_axis(a.xaxis, [0.25, 1, 4, 16], ["1/4", "1", "4", "16"])
    S.log_axis(a.yaxis, [0.5, 1, 2, 4], ["1/2", "1", "2", "4"])
    a.set_xlim(0.18, 24)
    a.set_ylim(0.38, 5.5)
    a.set_xlabel(S.L_R)
    a.set_ylabel(r"$\tau$ from conductance sums")
    t4 = WT["init_draws"]["196_784"]["tau_mean"]
    S.val(NAME, "tau from the conductance sums at N_h = 4 N_v (196, 784)", t4, SRC + "wired_tau.json (init_draws.196_784.tau_mean)", "%.3f")
    S.text(a, 11, 2.3, r"$\sqrt{r}$", ha="left", va="center", size=S.FS_MIN)
    h = [Line2D([], [], ls="", marker="o", ms=S.MS + 0.3, mfc="white", mec=S.CIRCUIT, mew=0.8, label="Initialization"),
         Line2D([], [], ls="", marker="D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, label="After onset")]
    a.legend(handles=h, loc="upper left", fontsize=S.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    S.letter(fig, 74, 2, "b")


def panel_c(fig, CUR, RE):
    b = S.axmm(fig, 140, 7, 41, 34)
    for arm, ls, lw in (("paper", "-", S.LW), ("rbm_y1", S.DASH, S.LW_THIN + 0.1)):
        Ws, CVs, CHs = [], [], []
        for s in (0, 1, 2):
            c, nv, nh = curve(CUR, arm, s)
            m = np.isfinite(c["chiabs_u1"]) & (c["step"] <= 160)
            Ws.append(c["weff_u1"][m]); CVs.append(c["chiabs_u1"][m] * nv); CHs.append(c["chiabsh_u1"][m] * nh)
        n = min(len(w) for w in Ws)
        w = np.mean([x[:n] for x in Ws], 0)
        b.plot(w, np.mean([x[:n] for x in CHs], 0), color=S.COLD, ls=ls, lw=lw)
        b.plot(w, np.mean([x[:n] for x in CVs], 0), color=S.HOT, ls=ls, lw=lw)
    b.set_xlim(0.85, 1.5)
    b.set_ylim(0, 10.5)
    b.set_xticks([0.9, 1.1, 1.3, 1.5])
    b.set_xlabel(S.L_WEFF)
    b.set_ylabel(S.L_CHI)
    a_c = RE["m14_h784|paper"]["agg"]["chi_h_over_chi_v"]["mean"]
    a_2 = RE["m14_h784|rbm_y1"]["agg"]["chi_h_over_chi_v"]["mean"]
    S.text(b, 0.03, 0.97, r"$\chi_h/\chi_v$", ha="left", va="top", transform=b.transAxes, size=S.FS_MIN)
    S.text(b, 0.03, 0.88, S.val(NAME, "chi_h/chi_v, circuit", a_c, SRC + "running_example.json (m14_h784|paper, chi_h_over_chi_v.mean)", "%.3f"), ha="left",
           va="top", transform=b.transAxes, size=S.FS_MIN, color=S.CIRCUIT)
    S.text(b, 0.03, 0.80, S.val(NAME, "chi_h/chi_v, two-temperature RBM", a_2, SRC + "running_example.json (m14_h784|rbm_y1)", "%.3f"), ha="left", va="top",
           transform=b.transAxes, size=S.FS_MIN, color=S.MODEL)
    h = [Line2D([], [], color=S.INK, lw=S.LW, label="Circuit"), Line2D([], [], color=S.INK, lw=S.LW_THIN + 0.1, ls=S.DASH, label="2T RBM")]
    b.legend(handles=h, loc="upper right", fontsize=S.FS_MIN, handlelength=1.3, borderaxespad=0.0)
    S.letter(fig, 128, 2, "c")


def panel_d(fig, RE, OWN):
    c = S.axmm(fig, 14, 56, 44, 34)
    xs = np.array([0.38, 5.5])
    c.plot(xs, xs, color=S.BLACK, lw=S.LW_GUIDE, zorder=1, ls=S.DASH)
    for tau, ratio, mach, prot in ratio_points(RE, OWN):
        col = S.CIRCUIT if mach == "circuit" else S.MODEL
        mk = "D" if mach == "circuit" else "o"
        c.plot(tau * (1.0 if mach == "circuit" else 1.1), ratio, mk, ms=S.MS - (0.4 if mk == "D" else 0.2), mfc=col if prot == "dense" else "white", mec=col,
               mew=0.6, zorder=4 if mach == "circuit" else 3)
    c.set_xscale("log")
    c.set_yscale("log")
    S.log_axis(c.xaxis, [0.5, 1, 2, 4], ["1/2", "1", "2", "4"])
    S.log_axis(c.yaxis, [0.5, 1, 2, 4], ["1/2", "1", "2", "4"])
    c.set_xlim(0.38, 5.5)
    c.set_ylim(0.38, 5.5)
    c.set_xlabel(r"$\tau=\sqrt{r}$")
    c.set_ylabel(S.L_RATIO + " at the peak")
    h = [Line2D([], [], ls="", marker="D", ms=S.MS - 0.4, mfc=S.CIRCUIT, mec=S.CIRCUIT, label="Circuit"),
         Line2D([], [], ls="", marker="o", ms=S.MS - 0.2, mfc=S.MODEL, mec=S.MODEL, label="2T RBM")]
    c.legend(handles=h, loc="upper left", fontsize=S.FS_MIN, handletextpad=0.05, borderaxespad=0.1, labelspacing=0.2)
    S.letter(fig, 1, 51, "d")


def panel_e(fig, CUR, RE):
    e = S.axmm(fig, 86, 56, 36, 34)
    for arm, col, ls in (("paper", S.CIRCUIT, "-"), ("rbm_y1", S.MODEL, S.DASH)):
        for s in (0, 1, 2):
            cv, nv, nh = curve(CUR, arm, s)
            ok = np.isfinite(cv["sig_sigma_lin_cv"])
            st, lin, w = cv["step"][ok], cv["sig_sigma_lin_cv"][ok], cv["weff_u1"][ok]
            q0 = lin[:5].mean()
            m = st <= 400
            e.plot(w[m], lin[m] / q0, color=col, ls=ls, lw=S.LW_THIN + 0.2, alpha=0.95)
    agg = RE["m14_h784|paper"]["agg"]
    kb, wp = agg["kink_breakpoint"]["mean"], agg["w_at_peak"]["mean"]
    e.axvline(kb, color=S.BLACK, lw=S.LW_GUIDE, ls=DOT_, zorder=0)
    e.axvline(wp, color=S.GRAY, lw=S.LW_GUIDE, ls=S.DASH, zorder=0)
    S.text(e, kb - 0.006, 0.36, r"Kink %s" % S.val(NAME, "measured kink, circuit", kb, SRC + "running_example.json (m14_h784|paper, kink_breakpoint.mean)", "%.3f"),
           ha="right", va="center", size=S.FS_MIN)
    S.text(e, wp + 0.006, 0.36, r"$\chi$ peak %s" % S.val(NAME, "chi peak coupling, circuit", wp, SRC + "running_example.json (m14_h784|paper, w_at_peak.mean)", "%.2f"),
           ha="left", va="center", size=S.FS_MIN, color=S.GRAY)
    e.set_xlim(0.95, 1.35)
    e.set_ylim(0.3, 1.05)
    e.set_xlabel(S.L_WEFF)
    e.set_ylabel(S.L_Q)
    h = [Line2D([], [], color=S.CIRCUIT, lw=S.LW, label="Circuit"), Line2D([], [], color=S.MODEL, lw=S.LW_THIN + 0.2, ls=S.DASH, label="2T RBM")]
    e.legend(handles=h, loc="upper right", fontsize=S.FS_MIN, handlelength=1.4, borderaxespad=0.1)
    S.letter(fig, 74, 51, "e")


DOT_ = (0, (1, 1.2))


def panel_f(fig):
    F = S.load_json(S.PAPERS / "data" / "v6" / "foundry_t32.json")
    f = S.axmm(fig, 140, 56, 41, 34)
    qs = [("chi_u1", r"$\chi_v$"), ("chih_u1", r"$\chi_h$"), ("flips", "Flips"), ("sig_sigma_lin_cv", "Heat")]
    shapes = [("24x8", "s", "(24, 8)"), ("16x16", "o", "(16, 16)"), ("8x24", "h", "(8, 24)")]
    f.axhspan(0.98, 1.02, color=S.BAND, lw=0, zorder=0)
    f.axhline(1.0, color=S.BLACK, lw=S.LW_GUIDE, zorder=1)
    for i, (q, lab) in enumerate(qs):
        for j, (sh, mk, slab) in enumerate(shapes):
            D = F["shapes"][sh]
            r = np.array(D["phys_" + q]) / np.array(D[q])
            x = i + (j - 1) * 0.22
            f.errorbar([x], [r.mean()], yerr=[r.std()], fmt=mk, ms=S.MS - 0.2 + (0.5 if mk == "h" else 0), mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW,
                       ecolor=S.GREEN_DARK, elinewidth=0.6, capsize=1.0, zorder=4)
            S.val(NAME, "paired transistor/chain, %s, %s" % (q, sh), float(r.mean()), SRC_F + " (shapes.%s phys_%s / %s, mean over latch checkpoints)" % (sh, q, q), "%.3f")
    f.set_xticks(range(4))
    f.set_xticklabels([l for _, l in qs])
    f.set_xlim(-0.5, 3.5)
    f.set_ylim(0.88, 1.12)
    f.set_yticks([0.9, 0.95, 1.0, 1.05, 1.1])
    f.set_ylabel("Transistor / chain")
    h = [Line2D([], [], ls="", marker=mk, ms=S.MS - 0.2 + (0.5 if mk == "h" else 0), mfc=S.CIRCUIT, mec=S.BLACK, mew=S.MEW, label=lab) for _, mk, lab in shapes]
    f.legend(handles=h, loc="upper left", ncol=3, fontsize=S.FS_MIN, handletextpad=0.05, columnspacing=0.6, borderaxespad=0.1, title=r"$(N_v, N_h)$",
             title_fontsize=S.FS_MIN)
    S.letter(fig, 128, 51, "f")


def main():
    RE = S.load_json(P3 / "running_example.json")
    WT = S.load_json(P3 / "wired_tau.json")
    OWN = S.load_json(P3 / "own_size.json")
    CUR = S.npz("circuit_curves.npz")
    fig = S.figure(100)
    panel_a(fig)
    panel_b(fig, WT)
    panel_c(fig, CUR, RE)
    panel_d(fig, RE, OWN)
    # row 2 left: the circuit schematic sits above; e and f
    panel_e(fig, CUR, RE)
    panel_f(fig)
    return S.save(fig, NAME)


if __name__ == "__main__":
    main()
