"""Shared figure style: Open Sans at final size, the Nature Communications panel look. Every figure script imports it.
"""
import matplotlib.pyplot as plt

import style_fig12 as _B
from style_fig12 import *  # noqa: F401,F403  (palette, canvas, saving, assembly, box())

FS_PANEL, FS_LABEL, FS_TICK, FS_LEGEND, FS_NOTE, FS_MIN = 8.0, 6.0, 5.5, 5.5, 5.5, 5.0
W_SINGLE, W_ONEHALF, W_DOUBLE = 88.0, 120.0, 180.0


def apply():
    _B.apply()
    plt.rcParams.update({
        "font.size": FS_LABEL, "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS_LEGEND,
    })


def panel_fig(w_mm, h_mm):
    fig = _B.A.panel_fig(w_mm, h_mm)
    apply()
    return fig
