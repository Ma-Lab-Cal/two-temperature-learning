"""Drawing helpers for Fig. 1 (the two-layer machine and the response curves).
"""
import math

import numpy as np
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch, RegularPolygon, Rectangle
from matplotlib.lines import Line2D

import style as S

NAME = "fig1_concept"
RNG = np.random.default_rng(7)


def panel_a(fig):
    ax = S.axmm(fig, 2, 6, 25, 50)
    S.blank(ax, (0, 10), (0, 20))
    ys = (16.5, 10.3, 4.1)
    # comparator with a noisy threshold
    y = ys[0]
    ax.add_patch(Polygon([[0.6, y - 1.3], [0.6, y + 1.3], [3.0, y]], closed=True, fc="white", ec=S.BLACK, lw=0.7, zorder=5))
    ax.text(0.85, y + 0.62, "+", fontsize=S.FS_MIN, va="center", ha="left")
    ax.text(0.85, y - 0.62, "−", fontsize=S.FS_MIN, va="center", ha="left")
    for dy in (0.62, -0.62):
        ax.plot([0.0, 0.6], [y + dy, y + dy], color=S.BLACK, lw=0.6)
    ax.plot([3.0, 3.6], [y, y], color=S.BLACK, lw=0.6)
    zz = np.linspace(-1, 1, 50)
    ax.plot(4.3 + 1.2 * zz, y - 0.9 + 1.6 * np.exp(-zz ** 2 * 5), color=S.BLACK, lw=0.7)
    ax.text(5.0, y - 1.7, "threshold\nnoise", fontsize=S.FS_MIN, ha="center", va="top", linespacing=1.0)
    ax.text(0.0, y + 2.2, "Comparator", fontsize=S.FS_NOTE, ha="left", va="center")
    # stochastic magnet: double well
    y = ys[1]
    xx = np.linspace(0.2, 6.0, 120)
    ax.plot(xx, y - 0.9 + 0.5 * ((xx - 3.1) ** 2 - 4.0) ** 2 / 4.0, color=S.BLACK, lw=0.7)
    ax.add_patch(Circle((1.25, y - 0.55), 0.38, fc=S.GRAY_LIGHT, ec=S.BLACK, lw=0.5, zorder=6))
    ax.annotate("", xy=(4.6, y + 0.0), xytext=(1.6, y + 0.0), arrowprops=dict(arrowstyle="-|>", lw=0.5, color=S.BLACK, mutation_scale=5,
                                                                            connectionstyle="arc3,rad=-0.45"))
    ax.text(0.0, y + 2.2, "Stochastic magnet", fontsize=S.FS_NOTE, ha="left", va="center")
    # transistor thermal current
    y = ys[2]
    tt = np.linspace(0.2, 6.0, 140)
    ax.plot(tt, y + 0.45 * RNG.standard_normal(140), color=S.BLACK, lw=0.45)
    ax.plot([0.2, 6.0], [y, y], color=S.GRAY, lw=0.6, ls=S.DASH)
    ax.text(0.0, y + 2.2, "Transistor current", fontsize=S.FS_NOTE, ha="left", va="center")
    for y in ys:
        ax.annotate("", xy=(8.6, 10.3 + (y - 10.3) * 0.25), xytext=(6.6, y), arrowprops=dict(arrowstyle="-|>", lw=0.5, color=S.GRAY, mutation_scale=5))
    # the response
    r = S.axmm(fig, 31, 12, 15, 33)
    x = np.linspace(-3, 3, 200)
    from scipy.special import ndtr
    r.plot(x, ndtr(x / 0.35), color=S.COLD, lw=S.LW)
    r.plot(x, ndtr(x / 1.4), color=S.HOT, lw=S.LW)
    r.set_xlim(-3, 3)
    r.set_ylim(0, 1.02)
    r.set_xticks([0])
    r.set_yticks([0, 0.5, 1])
    r.set_yticklabels(["0", "", "1"])
    r.set_xlabel("Input field", labelpad=1)
    r.set_ylabel(r"$P(s=+1)$", labelpad=1)
    S.text(r, -2.8, 0.93, "Cold", color=S.COLD, ha="left")
    S.text(r, 2.9, 0.22, "Hot", color=S.HOT, ha="right")
    S.letter(fig, 1, 2, "a")


def node(ax, x, y, kind, fc, s=0.42, ec=S.BLACK, lw=0.5, z=6):
    if kind == "v":
        ax.add_patch(Rectangle((x - s, y - s), 2 * s, 2 * s, fc=fc, ec=ec, lw=lw, zorder=z))
    else:
        ax.add_patch(RegularPolygon((x, y), 6, radius=s * 1.18, fc=fc, ec=ec, lw=lw, zorder=z))


def panel_b(fig):
    ax = S.axmm(fig, 50, 5, 46, 52)
    S.blank(ax, (0, 10), (0, 11.3))
    # baths
    ax.add_patch(FancyBboxPatch((0.25, 8.0), 9.5, 2.25, boxstyle="round,pad=0.02,rounding_size=0.35", fc="#e6eef6", ec=S.COLD, lw=0.7, zorder=0))
    ax.add_patch(FancyBboxPatch((0.25, 0.4), 9.5, 2.25, boxstyle="round,pad=0.02,rounding_size=0.35", fc="#fbefe0", ec=S.HOT, lw=0.7, zorder=0))
    xh = np.linspace(1.0, 7.4, 6)
    xv = np.linspace(1.6, 6.8, 4)
    yh, yv = 8.85, 1.55
    for a in xv:
        for b in xh:
            ax.plot([a, b], [yv + 0.45, yh - 0.5], color=S.BLACK, lw=0.35, alpha=0.75, zorder=1)
    for x in xh:
        node(ax, x, yh, "h", S.COLD)
    for x in xv:
        node(ax, x, yv, "v", S.HOT)
    ax.text(0.5, 9.85, r"Hidden layer, bath $T_h$ (cold)", fontsize=S.FS_NOTE, color=S.BLACK, ha="left", va="center")
    ax.text(0.5, 0.92 - 0.05, r"Visible layer, bath $T_v$ (hot)", fontsize=S.FS_NOTE, color=S.BLACK, ha="left", va="center")
    ax.text(4.2, 5.3, r"$w_{ij}$", fontsize=S.FS_LABEL, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.5), zorder=3)
    # heat current from the hot bath through the couplings to the cold bath
    yy = np.linspace(2.9, 7.55, 80)
    xw = 8.75 + 0.16 * np.sin((yy - 2.9) * 6.5)
    cols = [S.HOT, S.COLD]
    for i in range(len(yy) - 1):
        f = i / (len(yy) - 2)
        c = np.array(mpl_rgb(S.HOT)) * (1 - f) + np.array(mpl_rgb(S.COLD)) * f
        ax.plot(xw[i:i + 2], yy[i:i + 2], color=c, lw=1.4, solid_capstyle="round")
    ax.add_patch(FancyArrowPatch((8.75, 7.4), (8.75, 7.85), arrowstyle="-|>", mutation_scale=8, color=S.COLD, lw=1.2))
    ax.text(9.25, 5.25, r"Heat $Q$", fontsize=S.FS_NOTE, rotation=90, ha="center", va="center")
    S.letter(fig, 48, 2, "b")


def mpl_rgb(c):
    from matplotlib import colors
    return colors.to_rgb(c)


def panel_c(fig):
    ax = S.axmm(fig, 97, 4, 44, 54)
    S.blank(ax, (0, 10), (0, 12.3))
    yc = 7.2
    xv, xh = 1.3, 8.7
    # the loop: line width grows through each amplifier (gain), and returns to its start width when K_h K_v = 1
    from matplotlib.patches import FancyArrowPatch as FAP

    def seg(p, q, lw, rad, head=False, col=S.BLACK):
        ax.add_patch(FAP(p, q, arrowstyle="-|>" if head else "-", mutation_scale=7, lw=lw, color=col, connectionstyle="arc3,rad=%g" % rad,
                         shrinkA=0, shrinkB=0, zorder=3, capstyle="round"))

    yt, yb = 10.6, 3.8
    seg((xv, yc + 0.75), (4.1, yt), 0.8, -0.22)
    seg((5.9, yt), (xh, yc + 0.75), 2.2, -0.22, head=True)
    seg((xh, yc - 0.75), (5.9, yb), 2.2, -0.22)
    seg((4.1, yb), (xv, yc - 0.75), 0.8, -0.22, head=True)

    def amp(x, y, right, lab, col, dy):
        s_ = 0.9
        pts = [[x - s_, y - s_], [x - s_, y + s_], [x + s_, y]] if right else [[x + s_, y - s_], [x + s_, y + s_], [x - s_, y]]
        ax.add_patch(Polygon(pts, closed=True, fc=col, ec=S.BLACK, lw=0.6, zorder=4))
        ax.text(x, y + dy, lab, fontsize=S.FS_NOTE, ha="center", va="center")

    amp(5.0, yt, True, r"$\times K_h\propto1/T_h$", S.COLD, 1.35)
    amp(5.0, yb, False, r"$\times K_v\propto1/T_v$", S.HOT, -1.35)
    for x, lab, col in ((xv, r"$m_v$", S.HOT), (xh, r"$m_h$", S.COLD)):
        ax.add_patch(FancyBboxPatch((x - 0.9, yc - 0.62), 1.8, 1.24, boxstyle="round,pad=0.02,rounding_size=0.25", fc="white", ec=col, lw=1.0, zorder=5))
        ax.text(x, yc, lab, fontsize=S.FS_LABEL + 0.5, ha="center", va="center", zorder=6)
    ax.text(5.0, yc + 0.45, r"$K_hK_v=1$", fontsize=S.FS_NOTE, ha="center", va="center")
    ax.text(5.0, yc - 0.45, "feature learned", fontsize=S.FS_MIN, ha="center", va="center")
    # the split of the critical fluctuation: chi_h/chi_v = tau (drawn at tau = 2)
    xx = np.linspace(-1, 1, 80)
    for x0, amp_, col, lab in ((2.6, 1.0, S.HOT, r"$\chi_v$"), (7.4, 2.0, S.COLD, r"$\chi_h$")):
        base = 0.35
        ax.fill_between(x0 + 1.2 * xx, base, base + 0.75 * amp_ * np.exp(-xx ** 2 * 6), color=col, alpha=0.85, lw=0)
        ax.text(x0, base + 0.75 * amp_ + 0.15, lab, fontsize=S.FS_NOTE, ha="center", va="bottom")
    ax.plot([1.0, 9.0], [0.35, 0.35], color=S.BLACK, lw=0.5)
    ax.text(5.0, 1.05, r"$\chi_h/\chi_v=\tau$", fontsize=S.FS_NOTE, ha="center", va="center")
    ax.text(5.0, 0.35 - 0.12, r"$K_h/K_v=\tau/r$: the colder layer fluctuates more", fontsize=S.FS_MIN, ha="center", va="top")
    S.letter(fig, 96, 2, "c")
