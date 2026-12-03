"""Style shim that runs v6/mf_class/figs.py under the shared figure style (used by si_mf_class).
"""
import importlib.util
import json
import math
import shutil
import sys
import types
from pathlib import Path

import numpy as np

import style as S

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.text import Text  # noqa: E402

EXT = S.EXT
W_IN = S.FULL_MM / 25.4


def fake_ncstyle():
    m = types.ModuleType("ncstyle")
    m.setup = S.setup
    m.BLACK, m.GREY, m.GRAY, m.TEXT_COLOR = S.BLACK, S.GRAY, S.GRAY, S.TEXT
    m.COLD, m.HOT, m.COLD_LIGHT, m.HOT_LIGHT = S.BLUE, S.ORANGE, S.BLUE_LIGHT, S.ORANGE_LIGHT
    m.TRAIN, m.PINK, m.ORANGE, m.GREEN, m.BLUE = S.INK, S.ROSE, S.ORANGE, S.GREEN, S.BLUE
    m.HEAT, m.FLIP, m.NEUTRAL, m.BORDER, m.HEX_GREY = S.ORANGE, S.GREEN, S.BAND, "#b8b8b8", S.GRAY_LIGHT
    m.C_2T, m.C_RKM, m.C_RBM = S.INK, S.GREEN, S.GRAY
    m.ERROR_LW, m.ERROR_CAP = 0.5, 1.0
    m.LEGEND_SIZE, m.TEXT_SIZE, m.TICK_SIZE = S.FS_MIN, S.FS_LABEL, S.FS_TICK
    m.NAT_2COL, m.NAT_1COL = W_IN, S.COL_MM / 25.4
    m.HEAT_CMAP, m.DIV_CMAP = S.HEAT_CMAP, mpl.colormaps["PuOr"]
    m.tau_color = S.tau_color
    m.title = lambda ax, *a, **k: None
    m.panel = lambda ax, l, x=-0.2, y=1.03, **k: ax.text(x, y, l, transform=ax.transAxes, fontsize=S.FS_PANEL, fontweight="bold", va="bottom", ha="left")
    return m


def polish(fig):
    """Clamp text sizes, restyle axes; panel letters (single bold characters) become 8 pt lower case."""
    for ax in fig.axes:
        is_img = bool(ax.images)
        for k in ("top", "right"):
            if not is_img:
                ax.spines[k].set_visible(False)
        for sp in ax.spines.values():
            sp.set_linewidth(S.LW_AX if not is_img else 0.5)
        ax.tick_params(labelsize=S.FS_TICK, width=0.5, length=2.2)
        ax.xaxis.label.set_size(S.FS_LABEL)
        ax.yaxis.label.set_size(S.FS_LABEL)
        t_ = ax.get_title()
        if len(t_) > 18:
            ax.set_title("")
        elif t_:
            ax.set_title(t_[0].upper() + t_[1:] if t_[0].isalpha() and t_[0].islower() else t_, fontsize=S.FS_LABEL, pad=2.5)
        for lab in (ax.xaxis.label, ax.yaxis.label):
            tx = lab.get_text()
            if tx and tx[0].isalpha() and tx[0].islower():
                lab.set_text(tx[0].upper() + tx[1:])
        for ln in ax.get_lines():
            if mpl.colors.to_hex(ln.get_color()).lower() == "#c85a1e":
                ln.set_color(S.BLACK)
        leg = ax.get_legend()
        if leg:
            leg.set_frame_on(False)
            for t in leg.get_texts():
                t.set_fontsize(S.FS_MIN)
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        fs = t.get_fontsize()
        if len(s) == 1 and s.isalpha() and t.get_fontweight() in ("bold", 700):
            t.set_text(s.lower())
            t.set_fontsize(S.FS_PANEL)
            continue
        if fs < S.FS_MIN:
            t.set_fontsize(S.FS_MIN)
        elif fs > 7.0:
            t.set_fontsize(7.0)


_saved = {}


def patch(name, h_scale=1.0):
    """Route the next figure's savefig to out_v6/<name>.(pdf|png) after polishing; resize it to 183 mm."""
    orig_save = Figure.savefig

    def savefig(self, fname, *a, **k):
        if name in _saved:
            return
        w, h = self.get_size_inches()
        self.set_size_inches(W_IN, h * W_IN / w * h_scale)
        polish(self)
        try:
            self.tight_layout(pad=0.5, w_pad=1.0, h_pad=1.0)
        except Exception:
            pass
        _saved[name] = True
        warns = S.check(self)
        orig_save(self, S.OUT / f"{name}.pdf")
        orig_save(self, S.OUT / f"{name}.png", dpi=400)
        print("wrote %s (%d warnings)" % (name, len(warns)))
        for w_ in warns:
            print("   WARN", w_)

    Figure.savefig = savefig
    return orig_save


def load_module(path, name, extra_paths=()):
    for p in extra_paths:
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
