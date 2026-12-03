"""Base panel style: sizes, palette, panel canvas, assembly, number logging.
"""
import json
import math
import os
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colors, font_manager  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGS = HERE.parent
PAPERS = FIGS.parent
DATA = PAPERS / "data" / "v52"
NEW = PAPERS / "data" / "new"
V6 = PAPERS / "data" / "v6"
OUT = FIGS / "out_v7"
PANELS = OUT / "panels"

for _f in (Path.home() / ".local/share/fonts").glob("*.[ot]tf"):
    try:
        font_manager.fontManager.addfont(str(_f))
    except Exception:
        pass
FONT_STACK = ["Open Sans", "Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]

# ---- sizes (pt, final size; nmi_style values) -----------------------------------------------------------------------------------------
FS_PANEL = 8
FS_TITLE = 7
FS_LABEL = 6
FS_TICK = 5
FS_SMALL = 5.5
FS_MIN = 5
LW = 1.0
LW_THIN = 0.6
LW_GUIDE = 0.6
MS = 3.2
MS_HEX = 3.8
MS_SMALL = 2.2
MEW = 0.45
RUN_MEW = 1.0
DASH = (0, (3.2, 1.6))
PAGE_W = 180.0           # mm, two-column width used by every v7 figure
MM = 1 / 25.4

# ---- palette (nmi_style colours; one colour per meaning) ------------------------------------------------------------------------------
ORANGE = "#d9892b"       # hotter layer
BLUE = "#4878a8"         # colder layer
BLUE_LIGHT = "#a9c1db"
GREEN = "#5f9d5d"        # the circuit (restricted Kirchhoff machine)
GRAY = "#7a7a7a"         # one temperature
GRAY_LIGHT = "#c4c4c4"
INK = "#2b2b2b"          # two-temperature RBM (probit) and measured data with no other meaning
ROSE = "#c45c84"         # logistic noise law
BLACK = "#000000"
HOT, COLD, CIRCUIT, PROBIT, LOGISTIC = ORANGE, BLUE, GREEN, INK, ROSE
TAU_CMAP = colors.LinearSegmentedColormap.from_list("tau6", [matplotlib.colormaps["Purples"](0.28 + 0.72 * i / 255) for i in range(256)])
TAU_LOG2 = (-4.0, 4.0)
HEAT_CMAP = "magma"
FEAT_CMAP = "PRGn"
SPIN_CMAP = colors.ListedColormap(["#ffffff", "#1c1c1c"])

L_TAU = r"Temperature ratio $\tau=T_v/T_h$"
L_WEFF = r"Effective coupling $w_{\rm eff}$"
L_Q = r"Heat flow $Q/Q_0$"
L_E = r"Ordered overlap $e$"
L_CHI = r"Susceptibility $\chi$"
L_UPD = "Training update"


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": FONT_STACK, "font.size": FS_LABEL, "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE, "legend.fontsize": FS_SMALL, "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 1.5, "ytick.major.pad": 1.5, "axes.labelpad": 2.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 400, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2,
        "mathtext.fontset": "custom", "mathtext.rm": "Open Sans", "mathtext.it": "Open Sans:italic", "mathtext.bf": "Open Sans:bold",
        "mathtext.fallback": "stixsans", "axes.unicode_minus": True,
    })


apply_style()


# ---- panels ---------------------------------------------------------------------------------------------------------------------------
def panel(w_mm, h_mm, box=None):
    """A panel figure of exactly w x h mm; box = (left, bottom, right, top) margins in mm of its one axes (None: no axes)."""
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    if box is None:
        return fig, None
    return fig, add_mm(fig, w_mm, h_mm, box[0], box[1], w_mm - box[0] - box[2], h_mm - box[1] - box[3])


def add_mm(fig, w_mm, h_mm, x, y, w, h):
    """Axes at (x, y) mm from the bottom left of a w_mm x h_mm figure, w x h mm."""
    return fig.add_axes([x / w_mm, y / h_mm, w / w_mm, h / h_mm])


def frame(ax, lw=0.6):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)


def tau_color(tau):
    lo, hi = TAU_LOG2
    return TAU_CMAP((math.log2(tau) - lo) / (hi - lo))


def tau_label(tau):
    return {0.5: "1/2", 0.25: "1/4", 2.0: "2", 4.0: "4", 8.0: "8", 1.0: "1", 16.0: "16"}.get(round(float(tau), 6), "%g" % tau)


def nstar(nv, nh, tau):
    """Shared size N_* (as v6 style.nstar)."""
    return (1.0 + tau) / (tau / nh + 1.0 / nv)


def log_axis(axis, ticks, labels=None):
    from matplotlib.ticker import FixedLocator, NullLocator
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_minor_locator(NullLocator())
    axis.set_ticklabels(labels if labels is not None else ["%g" % t for t in ticks])


# ---- data -----------------------------------------------------------------------------------------------------------------------------
def load_json(p):
    with open(p) as f:
        return json.load(f)


def npz(name):
    z = np.load(DATA / name, allow_pickle=False)
    return {k: z[k] for k in z.files}


def general2t_curves():
    """The landed general-2t rows (not the circuit arm), as in v6 style.general2t_curves."""
    R = load_json(DATA / "general2t_curves.json")["runs"]
    out = []
    for name, c in R.items():
        if c["arm"] == "paper":
            continue
        arr = lambda k: np.array([np.nan if x is None else x for x in c[k]], float)
        w, cv, ch, st = arr("weff"), arr("chiv"), arr("chih"), arr("step")
        ok = np.isfinite(w) & (w < 1.9)
        out.append(dict(name=name, nv=c["nv"], nh=c["nh"], tau=c["tau"], arm=c["arm"], seed=c["seed"], w=w[ok], cv=cv[ok], ch=ch[ok], st=st[ok],
                        pv=float(np.nanmax(cv[ok])), ph=float(np.nanmax(ch[ok])), ex=(c["nv"] == 196 and c["nh"] == 784 and c["arm"] == "rbm_y1")))
    return out


# ---- numbers --------------------------------------------------------------------------------------------------------------------------
_NUMS = {}


def val(fig_name, label_, value, source, fmt="%.2f"):
    s = fmt % value
    _NUMS.setdefault(fig_name, []).append(dict(label=label_, shown=s, source=source))
    return s


def dump_numbers(fig_name):
    d = OUT / "_numbers"
    d.mkdir(parents=True, exist_ok=True)
    json.dump(_NUMS.get(fig_name, []), open(d / f"{fig_name}.json", "w"), indent=1)


# ---- checks, saving and assembly ------------------------------------------------------------------------------------------------------
def check(fig):
    """Text 5 to 7 pt (letters 8 pt), nothing outside the panel, no two texts overlapping (as v6 style.check)."""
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
        is_letter = len(s) == 1 and abs(size - FS_PANEL) < 1e-6
        if not is_letter and not (FS_MIN - 1e-6 <= size <= 7.0 + 1e-6):
            warns.append("size %.2f pt: %r" % (size, s[:40]))
        if b[0] < -0.5 or b[1] < -0.5 or b[2] > W + 0.5 or b[3] > H + 0.5:
            warns.append("outside panel: %r" % s[:40])
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, c = items[i][2], items[j][2]
            if min(a[2], c[2]) - max(a[0], c[0]) > 0.6 and min(a[3], c[3]) - max(a[1], c[1]) > 0.6:
                warns.append("overlap: %r / %r" % (items[i][1][:30], items[j][1][:30]))
    return warns


def save_panel(fig, name):
    """Save out_v7/panels/<name>.pdf at its exact size (no tight bbox) and a PNG preview."""
    PANELS.mkdir(parents=True, exist_ok=True)
    warns = check(fig)
    fig.savefig(PANELS / f"{name}.pdf")
    fig.savefig(PANELS / f"{name}.png", dpi=400)
    plt.close(fig)
    print("panel %s: %d warnings" % (name, len(warns)))
    for w in warns:
        print("   WARN", w)
    return warns


def assemble(name, w_mm, h_mm, placements, letters):
    """Place panel PDFs on a w x h mm page. placements: (panel_name, x_mm, y_mm from the top); letters: (letter, x_mm, y_mm from the top)."""
    import shutil
    import tempfile
    fig = plt.figure(figsize=(w_mm * MM, h_mm * MM))
    fig.patch.set_alpha(0)
    for s, x, y in letters:
        fig.text(x / w_mm, 1 - y / h_mm, s, fontsize=FS_PANEL, fontweight="bold", ha="left", va="top")
    tmp = Path(tempfile.mkdtemp(prefix="asm_", dir=tempfile.gettempdir()))
    fig.savefig(tmp / "letters.pdf", transparent=True)
    plt.close(fig)
    puts = []
    for p, x, y in placements:
        shutil.copy(PANELS / f"{p}.pdf", tmp / f"{p}.pdf")
        hh = _pdf_height_mm(PANELS / f"{p}.pdf")
        puts.append(r"\put(%.3f,%.3f){\includegraphics{%s.pdf}}" % (x, h_mm - y - hh, p))
    puts.append(r"\put(0,0){\includegraphics{letters.pdf}}")
    tex = (r"\documentclass{article}\usepackage{graphicx}\usepackage[paperwidth=%.3fmm,paperheight=%.3fmm,margin=0mm]{geometry}"
           r"\pagestyle{empty}\setlength{\unitlength}{1mm}\begin{document}\noindent\begin{picture}(%.3f,%.3f)%s\end{picture}\end{document}"
           % (w_mm, h_mm, w_mm, h_mm, "".join(puts)))
    (tmp / "page.tex").write_text(tex)
    r = subprocess.run(["tectonic", "-X", "compile", "--untrusted", "page.tex"], cwd=tmp, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copy(tmp / "page.pdf", OUT / f"{name}.pdf")
    subprocess.run(["pdftoppm", "-png", "-r", "400", "-singlefile", str(OUT / f"{name}.pdf"), str(OUT / name)], check=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("wrote", OUT / f"{name}.pdf")


def _pdf_height_mm(p):
    import re
    s = open(p, "rb").read()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s+([\d.\-]+)\s*\]", s)
    return (float(m.group(4)) - float(m.group(2))) / 72 * 25.4
