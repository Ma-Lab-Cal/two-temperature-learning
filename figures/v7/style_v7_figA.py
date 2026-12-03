"""Style bridge between the v6 helper modules and style_v7.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "v6"))
import style as V6  # noqa: E402  (palette, labels, data readers, text checks of v6)

OUT = HERE.parent / "out_v7"
PANELS = OUT / "panels"
NUMS = HERE / "_numbers"

for _f in (Path.home() / ".local/share/fonts").glob("*.[ot]tf"):
    try:
        font_manager.fontManager.addfont(str(_f))
    except Exception:
        pass
FONT_STACK = ["Open Sans", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]

# ---- sizes (pt) and geometry (mm) -----------------------------------------------------------------------------------------------------
FS_PANEL, FS_TITLE, FS_LABEL, FS_TICK, FS_SMALL = 8, 6, 6, 5, 5
PAGE_W = 180.0           # two-column width, mm
COL_W = 88.0             # one column, mm
DPI = 600
MM = 1 / 25.4

# palette and labels (v6 values)
for _k in ("BLUE", "ORANGE", "GREEN", "GRAY", "GRAY_LIGHT", "INK", "ROSE", "BLACK", "TEXT", "COLD", "HOT", "CIRCUIT", "LOGISTIC", "LW", "LW_GUIDE",
           "DASH", "DOT", "MS", "MEW", "RUN_MEW", "CLOUD_CMAP", "FEAT_CMAP", "L_TAU", "L_R", "L_CHI", "L_RATIO", "L_UPD"):
    globals()[_k] = getattr(V6, _k)
layer_colors, tau_label, log_axis = V6.layer_colors, V6.tau_label, V6.log_axis
load_json, npz, general2t_curves, val = V6.load_json, V6.npz, V6.general2t_curves, V6.val
PAPERS, NEW, EXT = V6.PAPERS, V6.NEW, V6.EXT


def apply():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_STACK, "font.size": FS_LABEL,
        "axes.labelsize": FS_LABEL, "axes.titlesize": FS_TITLE, "legend.fontsize": FS_SMALL,
        "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.4, "ytick.minor.size": 1.4,
        "xtick.direction": "out", "ytick.direction": "out", "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
        "axes.labelpad": 1.5, "axes.titlepad": 2.0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 1.0, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI,
        "mathtext.fontset": "custom", "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic", "mathtext.bf": "Open Sans:bold",
        "mathtext.fallback": "stixsans",
    })


def panel_fig(w_mm, h_mm):
    """A panel canvas of exactly w_mm x h_mm."""
    apply()
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig._wmm, fig._hmm = w_mm, h_mm      # lets v6 drawing code (style.axmm) place axes in this canvas
    return fig


def ax_mm(fig, left, top, w, h, **kw):
    """Axes box at (left, top) mm from the panel canvas's top-left corner, w x h mm."""
    return fig.add_axes([left / fig._wmm, 1 - (top + h) / fig._hmm, w / fig._wmm, h / fig._hmm], **kw)


def save_panel(fig, name):
    """Save the panel at its exact canvas size (no cropping); return the text-check warnings (sizes 5 to 7 pt, overlaps, outside)."""
    PANELS.mkdir(parents=True, exist_ok=True)
    warns = V6.check(fig)
    fig.savefig(PANELS / f"{name}.pdf")
    fig.savefig(PANELS / f"{name}.png", dpi=DPI)
    plt.close(fig)
    print("panel %s: %d warnings" % (name, len(warns)))
    for w in warns:
        print("   WARN", w)
    return warns


def dump_numbers(fig_name, panel_prefixes):
    NUMS.mkdir(exist_ok=True)
    rows = [n for n in V6._NUMS if n["figure"] in panel_prefixes]
    for r in rows:
        r["figure"] = fig_name
    json.dump(rows, open(NUMS / f"{fig_name}.json", "w"), indent=1)


def assemble(name, w_mm, h_mm, placements, letter_dx=0.3, letter_dy=0.5):
    """Place panel PDFs on a w_mm x h_mm page. placements: (panel_name, x_mm, y_mm, letter or None), (x, y) the panel box's top-left from the
    page's top-left. Letters (8 pt bold) are drawn on an overlay at the box's top-left corner. Writes out_v7/<name>.pdf and .png."""
    try:
        import pypdf
    except ImportError:
        sys.path.insert(0, os.environ.get("PYPDF_PATH", ""))
        import pypdf
    from pypdf import PdfReader, PdfWriter, PageObject, Transformation
    pt = 72 / 25.4
    page = PageObject.create_blank_page(width=w_mm * pt, height=h_mm * pt)
    for pname, x, y, _ in placements:
        src = PdfReader(PANELS / f"{pname}.pdf").pages[0]
        ph = float(src.mediabox.height)
        page.merge_transformed_page(src, Transformation().translate(x * pt, (h_mm - y) * pt - ph))
    fig = panel_fig(w_mm, h_mm)
    for _, x, y, lab in placements:
        if lab:
            fig.text((x + letter_dx) / w_mm, 1 - (y + letter_dy) / h_mm, lab, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top")
    OUT.mkdir(parents=True, exist_ok=True)
    ov = PANELS / f"_{name}_letters.pdf"
    fig.savefig(ov, transparent=True)
    plt.close(fig)
    page.merge_page(PdfReader(ov).pages[0])
    wr = PdfWriter()
    wr.add_page(page)
    with open(OUT / f"{name}.pdf", "wb") as f:
        wr.write(f)
    subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", str(OUT / f"{name}.pdf"), str(OUT / name)], check=True)
    print("assembled %s (%.0f x %.0f mm, %d panels)" % (name, w_mm, h_mm, len(placements)))
