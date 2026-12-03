"""Base style: palette, canvas, saving and panel assembly.
"""
import matplotlib.pyplot as plt

import style_v7_figA as A
from style_v7_figA import *  # noqa: F401,F403  (palette, labels, data readers, ax_mm, save_panel, assemble, dump_numbers)

AXIS = "#34383D"
SPINE_LW, TICK_W, TICK_L, TICK_PAD = 0.55, 0.45, 2.0, 1.5
FS_LABEL, FS_TICK, FS_SMALL = 6.0, 6.0, 5.0
LW_CURVE = 0.9


def apply():
    A.apply()
    plt.rcParams.update({
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_SMALL,
        "axes.titlesize": FS_LABEL, "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": SPINE_LW,
        "axes.edgecolor": AXIS, "axes.labelcolor": AXIS, "text.color": AXIS, "xtick.color": AXIS, "ytick.color": AXIS,
        "xtick.labelcolor": AXIS, "ytick.labelcolor": AXIS, "xtick.top": False, "ytick.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": TICK_W, "ytick.major.width": TICK_W,
        "xtick.minor.width": 0.35, "ytick.minor.width": 0.35, "xtick.major.size": TICK_L, "ytick.major.size": TICK_L,
        "xtick.minor.size": 1.2, "ytick.minor.size": 1.2, "xtick.major.pad": TICK_PAD, "ytick.major.pad": TICK_PAD,
        "legend.frameon": False, "lines.linewidth": LW_CURVE, "axes.labelpad": 1.5,
    })


def panel_fig(w_mm, h_mm):
    fig = A.panel_fig(w_mm, h_mm)
    apply()
    return fig


def box(ax):
    """Full rectangular box in the axis colour (call after any spine change)."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(SPINE_LW)
        sp.set_edgecolor(AXIS)
    ax.tick_params(which="both", direction="out", top=False, right=False, colors=AXIS)
    return ax
