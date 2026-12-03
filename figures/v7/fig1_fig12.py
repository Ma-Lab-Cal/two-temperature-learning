"""Fig. 1 a to c: the two-temperature machine, the layer responses and the gain loop (drawings and analytic curves).
"""
import numpy as np
from matplotlib import colors
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, RegularPolygon, Rectangle

import style_final as S
import style_uniform  # noqa: F401  (uniform text sizes)
import fig1_concept as F1      # v6 drawings (on sys.path through style_v7_figA)
import style as V6

NAME = "fig1_concept"
PAGE_H = 64
BOXES = {"a": (0, 0, 58, 64), "b": (62, 0, 56, 64), "c": (124, 0, 56, 64)}
EDGE = S.AXIS


def canvas(p):
    w, h = BOXES[p][2:]
    fig = S.panel_fig(w, h)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def panel_a():
    K, X0 = 1.08, 2.0
    w, h = BOXES["a"][2:]
    fig = S.panel_fig(w, h)
    F1.place = lambda f, pp, xx, yy, ww, hh: V6.axmm(f, K * xx - K * X0 + 3.0, K * yy, K * ww, K * hh)
    F1.letter = lambda *a, **k: None
    F1.S.letter = lambda *a, **k: None
    F1.panel_a(fig)
    for ax in fig.axes:
        if ax.get_xlabel():                  # the response plot: boxed, standard ticks
            S.box(ax)
            ax.set_yticks([0, 0.5, 1])
            ax.set_yticklabels(["0", "0.5", "1"])
            ax.set_xticks([-2, 0, 2])
            for t in ax.texts:
                if t.get_text() == "Hot":
                    t.set_position((2.75, 0.30))
        for t in ax.texts:
            if t.get_text() == "threshold\nnoise":          # keep clear of the next device's title at the uniform 5.5 pt
                t.set_position((5.0, 15.45))
                t.set_linespacing(0.95)
            if t.get_color() in ("black", "#000000", V6.BLACK, V6.TEXT):
                t.set_color(EDGE)
    return S.save_panel(fig, "fig1_a")


def node(ax, x, y, kind, fc, s=2.3):
    if kind == "h":
        ax.add_patch(RegularPolygon((x, y), 6, radius=s * 0.62, orientation=np.pi / 6 * 0, fc=fc, ec=EDGE, lw=0.45, zorder=6))
    else:
        ax.add_patch(Rectangle((x - s * 0.5, y - s * 0.5), s, s, fc=fc, ec=EDGE, lw=0.45, zorder=6))


def panel_b():
    fig, ax = canvas("b")
    # baths (light fills, thin edges)
    ax.add_patch(FancyBboxPatch((3.5, 46.5), 49, 12.5, boxstyle="round,pad=0,rounding_size=1.8", fc="#eef3f9", ec=S.COLD, lw=0.5, zorder=0))
    ax.add_patch(FancyBboxPatch((3.5, 5.0), 49, 12.5, boxstyle="round,pad=0,rounding_size=1.8", fc="#fcf3e8", ec=S.HOT, lw=0.5, zorder=0))
    xh = np.linspace(8.5, 38.5, 6)
    xv = np.linspace(11.5, 35.5, 4)
    yh, yv = 50.5, 13.5
    for a in xv:
        for b in xh:
            ax.plot([a, b], [yv + 1.2, yh - 1.4], color="#8f969d", lw=0.3, alpha=0.8, zorder=1)
    for x in xh:
        node(ax, x, yh, "h", S.COLD)
    for x in xv:
        node(ax, x, yv, "v", S.HOT)
    ax.text(5.0, 56.2, r"Hidden layer, $N_h$ units, bath $T_h$", fontsize=S.FS_NOTE, color=EDGE, ha="left", va="center")
    ax.text(5.0, 7.6, r"Visible layer, $N_v$ units, bath $T_v$", fontsize=S.FS_NOTE, color=EDGE, ha="left", va="center")
    ax.text(23.5, 32.0, r"couplings $w_{ij}$", fontsize=S.FS_NOTE, color=EDGE, ha="center", va="center", bbox=dict(fc="white", ec="none", pad=1.0), zorder=3)
    # heat: one straight arrow, hot (bottom) to cold (top), shaded from orange to blue
    y = np.linspace(19.5, 43.1, 60)
    c0, c1 = np.array(colors.to_rgb(S.HOT)), np.array(colors.to_rgb(S.COLD))
    for i in range(len(y) - 1):
        f = i / (len(y) - 2)
        ax.plot([46.5, 46.5], y[i:i + 2], color=c0 * (1 - f) + c1 * f, lw=2.2, solid_capstyle="butt")
    ax.add_patch(Polygon([[44.9, 42.9], [48.1, 42.9], [46.5, 45.6]], closed=True, fc=S.COLD, ec="none"))
    ax.text(49.3, 31.0, r"heat $Q$", fontsize=S.FS_NOTE, color=EDGE, rotation=90, ha="center", va="center")
    ax.text(28.0, 61.6, r"$T_v>T_h$: hidden layer colder ($\tau=T_v/T_h>1$)", fontsize=S.FS_NOTE, color=S.GRAY, ha="center", va="center")
    return S.save_panel(fig, "fig1_b")


def panel_c():
    fig, ax = canvas("c")
    yc, xv, xh = 33.0, 9.0, 46.0
    yt, yb = 51.0, 15.0

    def arc(p, q, rad, head):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>" if head else "-", mutation_scale=7, lw=0.8, color=EDGE,
                                     connectionstyle="arc3,rad=%g" % rad, shrinkA=0, shrinkB=0, zorder=3))

    arc((xv, yc + 3.6), (24.0, yt), -0.25, False)
    arc((32.0, yt), (xh, yc + 3.6), -0.25, True)
    arc((xh, yc - 3.6), (32.0, yb), -0.25, False)
    arc((24.0, yb), (xv, yc - 3.6), -0.25, True)

    def amp(x, y, right, col):
        s = 4.0
        pts = [[x - s, y - s], [x - s, y + s], [x + s, y]] if right else [[x + s, y - s], [x + s, y + s], [x - s, y]]
        ax.add_patch(Polygon(pts, closed=True, fc=col, ec=EDGE, lw=0.5, zorder=4))

    amp(28.0, yt, True, S.COLD)
    amp(28.0, yb, False, S.HOT)
    ax.text(28.0, yt + 6.5, r"gain $K_h\propto 1/T_h$", fontsize=S.FS_NOTE, color=EDGE, ha="center", va="center")
    ax.text(28.0, yb - 6.5, r"gain $K_v\propto 1/T_v$", fontsize=S.FS_NOTE, color=EDGE, ha="center", va="center")
    for x, lab, col, sub in ((xv, r"$m_v$", S.HOT, "visible\nalignment"), (xh, r"$m_h$", S.COLD, "hidden\nalignment")):
        ax.add_patch(FancyBboxPatch((x - 4.3, yc - 3.2), 8.6, 6.4, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=col, lw=0.9, zorder=5))
        ax.text(x, yc, lab, fontsize=S.FS_LABEL, color=EDGE, ha="center", va="center", zorder=6)
    ax.text(28.0, yc + 2.6, "round trip", fontsize=S.FS_NOTE, color=EDGE, ha="center", va="center")
    ax.text(28.0, yc - 0.6, r"$K_hK_v=1$", fontsize=S.FS_LABEL, color=EDGE, ha="center", va="center")
    ax.text(28.0, yc - 4.0, "pattern learned", fontsize=S.FS_NOTE, color=EDGE, ha="center", va="center")
    return S.save_panel(fig, "fig1_c")


def main():
    w = panel_a() + panel_b() + panel_c()
    S.assemble(NAME, S.PAGE_W, PAGE_H, [(f"fig1_{p}", BOXES[p][0], BOXES[p][1], p) for p in "abc"])
    return w


if __name__ == "__main__":
    main()
