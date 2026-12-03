"""Style of the Supplementary curve figures, on top of style_v7.
"""
import style_final as F
import style_v7 as _D
from style_v7 import *  # noqa: F401,F403  (data paths and readers, palette, labels, val, dump_numbers, check, save_panel, assemble, add_mm)

FS_PANEL, FS_LABEL, FS_TICK, FS_LEGEND, FS_NOTE = F.FS_PANEL, F.FS_LABEL, F.FS_TICK, F.FS_LEGEND, F.FS_NOTE
FS_MIN = FS_SMALL = FS_TITLE = F.FS_LEGEND
W_SINGLE, W_ONEHALF, W_DOUBLE = F.W_SINGLE, F.W_ONEHALF, F.W_DOUBLE
AXIS_COLOR = F.AXIS
INK = F.AXIS
box = F.box


def panel(w_mm, h_mm, bx=None):
    """A canvas of exactly w x h mm in the style_final look; bx = (left, bottom, right, top) margins in mm of one boxed axes."""
    fig = F.panel_fig(w_mm, h_mm)
    if bx is None:
        return fig, None
    ax = _D.add_mm(fig, w_mm, h_mm, bx[0], bx[1], w_mm - bx[0] - bx[2], h_mm - bx[1] - bx[3])
    F.box(ax)
    return fig, ax


def axes(fig, w_mm, h_mm, x, y, w, h):
    """A boxed axes at (x, y) mm from the bottom left of the canvas."""
    return F.box(_D.add_mm(fig, w_mm, h_mm, x, y, w, h))


def image_frame(ax, lw=0.45):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)
        s.set_edgecolor(F.AXIS)


def colorbar_style(cb):
    cb.ax.tick_params(labelsize=FS_TICK, length=1.5, width=0.4, pad=1, colors=F.AXIS)
    cb.outline.set_linewidth(0.45)
    cb.outline.set_edgecolor(F.AXIS)
