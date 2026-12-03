"""Panel helpers on top of style_final (fig5_circuit and the Supplementary figures).
"""
import style_final as S
import style_v7_figC as _C
from style_final import *  # noqa: F401,F403

for _k in ("load_json", "npz", "NEW", "V6DATA", "DATA", "tau_color", "tau_label", "log_axis", "pow10", "blank", "frame", "BAND", "DASH", "DOT",
           "CIRCUIT", "PROBIT", "LOGISTIC", "MODEL", "INK", "GREEN_DARK", "GRAY_PALE", "GRAY", "GRAY_LIGHT", "BLUE", "ORANGE", "GREEN", "ROSE",
           "BLACK", "COLD", "HOT", "TAU_CMAP", "L_TAU", "L_R", "L_WEFF", "L_Q", "L_E", "L_CHI", "L_RATIO", "L_UPD", "MS", "MS_SMALL", "MS_HEX",
           "MEW", "LW", "LW_THIN", "LW_GUIDE", "NUMS", "val", "WARNINGS", "MM", "HERE", "PANELS"):
    if hasattr(_C, _k):
        globals()[_k] = getattr(_C, _k)

# the only text sizes: style_final's
FS_PANEL, FS_LABEL, FS_TICK, FS_NOTE, FS_LEG = S.FS_PANEL, S.FS_LABEL, S.FS_TICK, S.FS_NOTE, S.FS_LEGEND
FS_MIN = S.FS_NOTE          # the v7 scripts wrote legends and notes at FS_MIN; style_final sets both to 5.5 pt
TEXT = S.AXIS
AXIS, LW_BOX = S.AXIS, S.SPINE_LW
apply_style = S.apply


def panel(w_mm, h_mm, left=12.0, bottom=9.5, right=2.0, top=5.5, letter=None, box=True):
    """A w_mm x h_mm canvas (style_final.panel_fig) with one boxed axes inset by the margins (mm); letter 8 pt bold at the top-left corner."""
    fig = S.panel_fig(w_mm, h_mm)
    ax = S.ax_mm(fig, left, top, w_mm - left - right, h_mm - top - bottom)
    if box:
        S.box(ax)
    if letter:
        fig.text(0.5 / w_mm, 1 - 0.5 / h_mm, letter, fontsize=S.FS_PANEL, fontweight="bold", ha="left", va="top", color="black")
    return fig, ax


def text(ax, x, y, s, color=S.AXIS, size=S.FS_NOTE, ha="left", va="center", transform=None, **kw):
    return ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, transform=transform or ax.transData, **kw)


def save_panel(fig, name):
    for ax in fig.axes:                      # keep every data axes boxed after any spine change made by the drawing code
        if ax.axison and any(sp.get_visible() for sp in ax.spines.values()):
            S.box(ax)
    return _C.save_panel(fig, name)


assemble = _C.assemble
