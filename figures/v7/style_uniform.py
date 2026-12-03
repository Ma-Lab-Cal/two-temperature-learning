"""Uniform text sizes across the style modules.
"""
import matplotlib.figure as _mf
import matplotlib.pyplot as plt

import style_final as F


def _snap(t):
    s = t.get_fontsize()
    if str(t.get_fontweight()) in ("bold", "700") and s >= 7.5:
        t.set_fontsize(F.FS_PANEL)
    else:
        t.set_fontsize(F.FS_LABEL if s >= 5.95 else F.FS_NOTE)


def uniform(fig):
    for ax in fig.axes:
        ax.tick_params(axis="both", which="both", labelsize=F.FS_TICK)
        ax.xaxis.label.set_fontsize(F.FS_LABEL)
        ax.yaxis.label.set_fontsize(F.FS_LABEL)
        for tt in (ax.title, ax._left_title, ax._right_title):
            if tt.get_text():
                tt.set_fontsize(F.FS_LABEL)
        leg = ax.get_legend()
        if leg is not None:
            for t in leg.get_texts():
                t.set_fontsize(F.FS_LEGEND)
            if leg.get_title().get_text():
                leg.get_title().set_fontsize(F.FS_LEGEND)
        for t in ax.texts:
            _snap(t)
        for c in ax.get_children():          # annotations
            if c.__class__.__name__ == "Annotation" and c not in ax.texts:
                _snap(c)
    for t in fig.texts:
        _snap(t)
    for leg in fig.legends:
        for t in leg.get_texts():
            t.set_fontsize(F.FS_LEGEND)


_orig = _mf.Figure.savefig


def _savefig(self, *a, **k):
    uniform(self)
    return _orig(self, *a, **k)


if not getattr(_mf.Figure.savefig, "_uniform", False):
    _savefig._uniform = True
    _mf.Figure.savefig = _savefig


def unify_modules(*mods):
    """Set the size constants of older style modules to the style_final values and re-apply their rc settings."""
    for m in mods:
        for k, v in (("FS_PANEL", F.FS_PANEL), ("FS_TITLE", F.FS_LABEL), ("FS_LABEL", F.FS_LABEL), ("FS_TICK", F.FS_TICK),
                     ("FS_SMALL", F.FS_NOTE), ("FS_LEG", F.FS_LEGEND), ("FS_LEGEND", F.FS_LEGEND), ("FS_NOTE", F.FS_NOTE), ("FS_MIN", F.FS_MIN)):
            setattr(m, k, v)
        if hasattr(m, "apply_style"):
            m.apply_style()
    plt.rcParams.update({"axes.labelsize": F.FS_LABEL, "axes.titlesize": F.FS_LABEL, "xtick.labelsize": F.FS_TICK,
                         "ytick.labelsize": F.FS_TICK, "legend.fontsize": F.FS_LEGEND})
