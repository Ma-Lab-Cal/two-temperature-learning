"""Axes look of the curve panels, on top of style_v7.
"""
import matplotlib.pyplot as plt

from style_v7 import *  # noqa: F401,F403
import style_v7 as _S

AXIS_COLOR = "#34383D"
SPINE_LW = 0.55
TICK_W = 0.45
TICK_LEN = 2.0

plt.rcParams.update({
    "axes.spines.top": True, "axes.spines.right": True, "axes.edgecolor": AXIS_COLOR, "axes.linewidth": SPINE_LW,
    "axes.labelcolor": AXIS_COLOR, "text.color": AXIS_COLOR, "xtick.color": AXIS_COLOR, "ytick.color": AXIS_COLOR,
    "xtick.labelcolor": AXIS_COLOR, "ytick.labelcolor": AXIS_COLOR, "xtick.direction": "out", "ytick.direction": "out",
    "xtick.top": False, "ytick.right": False, "xtick.major.width": TICK_W, "ytick.major.width": TICK_W, "xtick.minor.width": 0.35,
    "ytick.minor.width": 0.35, "xtick.major.size": TICK_LEN, "ytick.major.size": TICK_LEN, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "legend.frameon": False, "axes.grid": False,
})
INK = AXIS_COLOR


def box(ax):
    """The reference look on one data axes (also applied to axes made before the rc update)."""
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(SPINE_LW)
        s.set_edgecolor(AXIS_COLOR)
    ax.tick_params(axis="both", which="both", direction="out", colors=AXIS_COLOR, top=False, right=False)
    ax.tick_params(axis="both", which="major", width=TICK_W, length=TICK_LEN, pad=1.5)
    return ax


def panel(w_mm, h_mm, bx=None):
    fig, ax = _S.panel(w_mm, h_mm, bx)
    if ax is not None:
        box(ax)
    return fig, ax


def image_frame(ax, lw=0.45):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)
        s.set_edgecolor(AXIS_COLOR)
