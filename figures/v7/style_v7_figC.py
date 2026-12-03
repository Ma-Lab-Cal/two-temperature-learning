"""Panel canvas, readers and assembly for the predicted-against-simulated and circuit figures.
"""
import json
import os
import subprocess
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent
PAPERS = FIGS.parent
REPO = PAPERS.parent
DATA = PAPERS / "data" / "v52"
NEW = PAPERS / "data" / "new"
V6DATA = PAPERS / "data" / "v6"
OUT = FIGS / "out_v7"
PANELS = OUT / "panels"

for _f in (Path.home() / ".local/share/fonts").glob("*.[ot]tf"):
    try:
        font_manager.fontManager.addfont(str(_f))
    except Exception:
        pass
FONT_STACK = ["Open Sans", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]

# ---- sizes (pt at final print size; Nature: 5 to 7 pt text, 8 pt bold panel letters) ----------------------------------------------------
FS_PANEL = 8.0
FS_LABEL = 6.0     # axis labels
FS_TICK = 5.0      # tick labels
FS_LEG = 5.5       # legends
FS_NOTE = 5.5      # in-panel text
FS_MIN = 5.0
LW, LW_THIN, LW_GUIDE, LW_AX = 1.0, 0.6, 0.6, 0.6
DASH = (0, (3.2, 1.6))
DOT = (0, (1, 1.3))
MS, MS_HEX, MS_SMALL, MEW = 3.2, 3.8, 2.2, 0.45
PAGE_W = 180.0     # mm, two-column width used for every v7 figure
MM = 1 / 25.4

# ---- palette (the v6 palette; blue the colder layer, orange the hotter, green the circuit) ----------------------------------------------
BLUE, ORANGE, GREEN = "#4878a8", "#d9892b", "#5f9d5d"
GREEN_DARK = "#3f7f2d"
GRAY, GRAY_LIGHT, GRAY_PALE = "#7a7a7a", "#c4c4c4", "#ececec"
INK, ROSE, BLACK, TEXT = "#2b2b2b", "#c45c84", "#000000", "#000000"
COLD, HOT = BLUE, ORANGE
CIRCUIT, MODEL, PROBIT, LOGISTIC = GREEN, INK, INK, ROSE
BAND = "#e9e9e9"
TAU_CMAP = mpl.colors.LinearSegmentedColormap.from_list("tau6", [mpl.colormaps["Purples"](0.28 + 0.72 * i / 255) for i in range(256)])
FEAT_CMAP = "PRGn"

L_TAU = r"Temperature ratio $\tau=T_v/T_h$"
L_R = r"Layer ratio $r=N_h/N_v$"
L_WEFF = r"Effective coupling $w_{\rm eff}$"
L_Q = r"Heat flow $Q/Q_0$"
L_E = r"Ordered overlap $e$"
L_CHI = r"Susceptibility $\chi$"
L_RATIO = r"$\chi_h/\chi_v$"
L_UPD = "Training update"


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_STACK, "font.size": FS_LABEL,
        "axes.labelsize": FS_LABEL, "axes.titlesize": FS_LABEL, "legend.fontsize": FS_LEG, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": LW_AX, "xtick.major.width": LW_AX, "ytick.major.width": LW_AX, "xtick.minor.width": 0.45, "ytick.minor.width": 0.45,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 1.6, "ytick.major.pad": 1.6, "axes.labelpad": 2.0, "axes.titlepad": 2.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": BLACK, "axes.labelcolor": TEXT,
        "xtick.color": BLACK, "ytick.color": BLACK, "text.color": TEXT,
        "lines.linewidth": LW, "lines.markersize": MS, "lines.markeredgewidth": MEW,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.25, "legend.columnspacing": 0.9,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "mathtext.fontset": "custom", "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic", "mathtext.bf": "Open Sans:bold",
        "mathtext.sf": "Open Sans", "mathtext.fallback": "stixsans",
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.unicode_minus": True,
    })


# ---- one panel = one figure at its planned canvas ---------------------------------------------------------------------------------------
def panel(w_mm, h_mm, left=12.0, bottom=9.5, right=2.0, top=5.0, letter=None):
    """A panel canvas of w_mm x h_mm with one axes inset by the given margins (mm); the panel letter sits at the canvas's top-left corner."""
    apply_style()
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig._wmm, fig._hmm = w_mm, h_mm
    ax = fig.add_axes([left / w_mm, bottom / h_mm, (w_mm - left - right) / w_mm, (h_mm - bottom - top) / h_mm])
    if letter:
        fig.text(0.5 / w_mm, 1 - 0.5 / h_mm, letter, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top")
    return fig, ax


def text(ax, x, y, s, color=TEXT, size=FS_NOTE, ha="left", va="center", transform=None, **kw):
    return ax.text(x, y, s, color=color, fontsize=size, ha=ha, va=va, transform=transform or ax.transData, **kw)


def log_axis(axis, ticks, labels=None):
    axis.set_major_locator(mpl.ticker.FixedLocator(ticks))
    axis.set_major_formatter(mpl.ticker.FixedFormatter(labels or ["%g" % t for t in ticks]))
    axis.set_minor_locator(mpl.ticker.NullLocator())


def pow10(axis):
    axis.set_major_locator(mpl.ticker.LogLocator(base=10, numticks=12))
    axis.set_major_formatter(mpl.ticker.LogFormatterMathtext())
    axis.set_minor_locator(mpl.ticker.LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    axis.set_minor_formatter(mpl.ticker.NullFormatter())


def frame(ax, lw=0.5):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(lw)


def blank(ax, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")


def tau_color(tau, lo=-4.0, hi=4.0):
    return TAU_CMAP((np.log2(tau) - lo) / (hi - lo))


def tau_label(tau):
    return {0.5: "1/2", 0.25: "1/4", 2.0: "2", 4.0: "4", 8.0: "8", 1.0: "1", 16.0: "16"}.get(round(float(tau), 6), "%g" % tau)


# ---- data and the numbers written on the figures ---------------------------------------------------------------------------------------
def load_json(p):
    with open(p) as f:
        return json.load(f)


def npz(name):
    z = np.load(DATA / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


NUMS = []


def val(fig_name, label_, value, source, fmt="%.2f"):
    """Log a number written on a figure with the stored file it comes from; return the formatted string."""
    s = fmt % value
    NUMS.append(dict(figure=fig_name, label=label_, shown=s, source=source))
    return s


# ---- checks, saving and assembly -------------------------------------------------------------------------------------------------------
def check(fig):
    """Text 5 to 7 pt (panel letters 8 pt), nothing outside the canvas, no two texts overlapping."""
    from matplotlib.text import Text
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    dpi = fig.dpi
    W, H = fig.get_size_inches() * 72
    skip = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            tol = 1e-9 + 1e-6 * abs(hi - lo)
            for tk in axis.majorTicks + axis.minorTicks:
                for lab in (tk.label1, tk.label2):
                    loc = tk.get_loc()
                    if (not ax.axison) or loc is None or loc < lo - tol or loc > hi + tol:
                        skip.add(id(lab))
    items = []
    for t in fig.findobj(Text):
        s = t.get_text().strip()
        if not s or not t.get_visible() or id(t) in skip:
            continue
        bb = t.get_window_extent(rend)
        b = (bb.x0 * 72 / dpi, bb.y0 * 72 / dpi, bb.x1 * 72 / dpi, bb.y1 * 72 / dpi)
        if b[2] - b[0] < 0.5 or b[3] - b[1] < 0.5:
            continue
        items.append((t, s, b))
    warns = []
    for t, s, b in items:
        size = t.get_fontsize()
        is_letter = len(s) == 1 and t.get_fontweight() in ("bold", 700) and abs(size - FS_PANEL) < 1e-6
        if not is_letter and not (FS_MIN - 1e-6 <= size <= 7.0 + 1e-6):
            warns.append("size %.2f pt: %r" % (size, s[:40]))
        if b[0] < -0.3 or b[1] < -0.3 or b[2] > W + 0.3 or b[3] > H + 0.3:
            warns.append("outside canvas: %r" % s[:40])
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, c = items[i][2], items[j][2]
            if min(a[2], c[2]) - max(a[0], c[0]) > 0.6 and min(a[3], c[3]) - max(a[1], c[1]) > 0.6:
                warns.append("overlap: %r / %r" % (items[i][1][:30], items[j][1][:30]))
    return warns


WARNINGS = []


def save_panel(fig, name):
    """Save the panel at exactly its canvas size (no tight crop): PDF for assembly, PNG at 600 dpi for review."""
    PANELS.mkdir(parents=True, exist_ok=True)
    w = check(fig)
    fig.savefig(PANELS / f"{name}.pdf")
    fig.savefig(PANELS / f"{name}.png", dpi=600)
    plt.close(fig)
    for x in w:
        WARNINGS.append("%s: %s" % (name, x))
        print("   WARN", name, x)
    return PANELS / f"{name}.pdf"


def assemble(name, w_mm, h_mm, placements):
    """Place panel PDFs (path, x_mm, y_mm from the page's top-left corner) on one w_mm x h_mm page; write <name>.pdf and a 400 dpi <name>.png."""
    from pypdf import PageObject, PdfReader, PdfWriter, Transformation
    pt = 72 / 25.4
    page = PageObject.create_blank_page(width=w_mm * pt, height=h_mm * pt)
    for path, x, y in placements:
        p = PdfReader(str(path)).pages[0]
        ph = float(p.mediabox.height)
        page.merge_transformed_page(p, Transformation().translate(x * pt, (h_mm - y) * pt - ph))
    wr = PdfWriter()
    wr.add_page(page)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.pdf", "wb") as f:
        wr.write(f)
    subprocess.run(["pdftoppm", "-r", "400", "-png", "-singlefile", str(OUT / f"{name}.pdf"), str(OUT / name)], check=True)
    print("wrote", OUT / f"{name}.pdf")
