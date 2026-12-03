"""Supplementary figure si_mf_class: the mean-field class of the first transition, drawn by v6/mf_class/figs.py (fig_si1) from
data/e4_mf_class. Writes figures/out_v7/si_mf_class.pdf.
"""
import sys
from pathlib import Path

import style_final as F
import style_v7_figA as S7
import style as V6
import si_figures as SI           # v6 shim: fake ncstyle, polish
import fig2_transition as F2      # v6: binder_panel, exponent_panel
from matplotlib.figure import Figure

NAME = "si_mf_class"
PAGE_H = 110
BOXES = {"af": (0, 0, 180, 110)}


def block_af():
    """Run fig_si1 and catch its figure at savefig: resize to 180 x 112 mm, polish (v6 rules), lay out, save as one panel canvas."""
    V6.setup()
    sys.modules["ncstyle"] = SI.fake_ncstyle()
    code = Path(__file__).resolve().parent.parent / "v6" / "mf_class"
    figs = SI.load_module(code / "figs.py", "mfc_figs", [code])
    figs.S = sys.modules["ncstyle"]
    orig = Figure.savefig
    got = {}

    def grab(self, fname, *a, **k):
        if "busy" in got:                  # the save inside save_panel
            return orig(self, fname, *a, **k)
        if "w" in got:                     # fig_si1's second save (png)
            return
        got["busy"] = True
        self.set_size_inches(180 * S7.MM, 110 * S7.MM)
        for k, v in (("FS_TICK", F.FS_TICK), ("FS_LABEL", F.FS_LABEL), ("FS_MIN", F.FS_LEGEND)):
            setattr(SI.S, k, v)                # style_final sizes for the v6 polish
        SI.polish(self)
        for ax in self.axes:
            if not ax.images:
                F.box(ax)
            for t in ax.texts:
                if t.get_fontsize() < F.FS_NOTE and len(t.get_text().strip()) > 1:
                    t.set_fontsize(F.FS_NOTE)
        self.tight_layout(pad=0.4, w_pad=1.6, h_pad=1.2)
        got["w"] = S7.save_panel(self, "si_mf_class_af")
        del got["busy"]

    Figure.savefig = grab
    try:
        figs.fig_si1()
    finally:
        Figure.savefig = orig
    return got["w"]


def panel(p):
    w, h = BOXES[p][2:]
    fig = S7.panel_fig(w, h)
    ax = S7.ax_mm(fig, 14, 4, w - 20, 36)
    (F2.binder_panel if p == "g" else F2.exponent_panel)(ax, NAME)
    return S7.save_panel(fig, f"si_mf_class_{p}")


def main():
    w = block_af()
    S7.assemble(NAME, F.W_DOUBLE, PAGE_H, [("si_mf_class_af", 0, 0, None)])
    S7.dump_numbers(NAME, {NAME})
    return w


if __name__ == "__main__":
    main()
